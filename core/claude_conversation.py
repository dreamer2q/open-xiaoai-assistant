"""Claude Code continuous conversation controller with OH2P LEDs, Thinking SFX, Steer & Barge-in."""

import array
import asyncio
import os
import re
import subprocess
import wave

import open_xiaoai_server

from core.claude import ClaudeManager, _is_silent_reply
from core.external_conversation import ExternalConversationController
from core.ref import get_kws, get_speaker, get_vad
from core.utils.config import ConfigManager
from core.utils.logger import logger


class ClaudeConversationController(ExternalConversationController):
    """Continuous conversation mode for native Claude Code backend.

    Features:
      - Clean audio handoff: closes idling remote `aplay` right after notify/thinking
        sounds so `miplayer` (`tts_play.sh`) never suffers ALSA dmixer underruns.
      - Soft periodic thinking sound: starts immediately when an utterance is dispatched
        to Claude, repeats gently at `thinking_sound.interval_seconds`, and stops cleanly
        the instant Claude replies, Steer triggers, or conversation exits.
      - Authentic OH2P 12-LED bar states (verified against OH2P `ledd` binary):
          listening       : LED 41 (`show_listen` mic wave) + `mic_audio` value=1
          listening_local : LED 13 (white center-out wave, no mipns FIFO required)
          thinking        : LED 2  (cyan left-right sweep, guarded against XiaoAI `shut_led 2`)
          speaking        : LED 3  (`show_tts` audio-length bar) + `mic_audio` value=2
          off             : shut 41/13/2/3/9/1 cleanly
      - Dynamic wake-word filtering/prefix-stripping derived from `wakeup.keywords`.
      - Non-destructive Steer while thinking + Barge-in interrupt while speaking.
    """

    CONFIG_PREFIX = "claude"
    BACKEND_NAME = "Claude"
    LOG_MODULE = "Claude Conv"
    WAKEUP_SOURCE = "claude"
    MANAGER = ClaudeManager

    _PCM_SAMPLE_RATE = 24000
    _PCM_BYTES_PER_SEC = _PCM_SAMPLE_RATE * 2

    _LED_CMDS = {
        "listening": (
            "/bin/shut_led 2 2>/dev/null; /bin/shut_led 3 2>/dev/null; "
            "/bin/shut_led 9 2>/dev/null; /bin/shut_led 13 2>/dev/null; /bin/show_led 41 2>/dev/null; "
            'ubus -t 1 call mic_audio set_event \'{"event":1,"value":1}\' >/dev/null 2>&1'
        ),
        "listening_local": (
            "/bin/shut_led 2 2>/dev/null; /bin/shut_led 3 2>/dev/null; "
            "/bin/shut_led 9 2>/dev/null; /bin/shut_led 41 2>/dev/null; /bin/show_led 13 2>/dev/null"
        ),
        "thinking": (
            "/bin/shut_led 41 2>/dev/null; /bin/shut_led 13 2>/dev/null; /bin/shut_led 3 2>/dev/null; "
            "/bin/shut_led 9 2>/dev/null; /bin/show_led 2 2>/dev/null"
        ),
        "speaking": (
            "/bin/shut_led 41 2>/dev/null; /bin/shut_led 13 2>/dev/null; /bin/shut_led 2 2>/dev/null; "
            "/bin/shut_led 9 2>/dev/null; /bin/show_led 3 2>/dev/null; "
            'ubus -t 1 call mic_audio set_event \'{"event":1,"value":2}\' >/dev/null 2>&1'
        ),
        "off": (
            "/bin/shut_led 41 2>/dev/null; /bin/shut_led 13 2>/dev/null; /bin/shut_led 2 2>/dev/null; "
            "/bin/shut_led 3 2>/dev/null; /bin/shut_led 9 2>/dev/null; "
            "/bin/shut_led 1 2>/dev/null"
        ),
    }

    _LED_THINKING_CHECK_CMD = (
        "ubus -t 1 call led status 2>/dev/null | grep -q 'current id 2' "
        "|| (/bin/shut_led 41 2>/dev/null; /bin/shut_led 13 2>/dev/null; "
        "/bin/shut_led 3 2>/dev/null; /bin/shut_led 9 2>/dev/null; /bin/show_led 2 2>/dev/null)"
    )

    _pending_paused_media: bool = False

    def __init__(
        self,
        *,
        initial_utterance: str | None = None,
        single_turn: bool = False,
        attach_busy_turn: bool = False,
        ack_sound: bool = False,
    ):
        super().__init__()
        self._initial_utterance: str | None = (
            initial_utterance.strip() if isinstance(initial_utterance, str) and initial_utterance.strip() else None
        )
        self._single_turn: bool = bool(single_turn)
        self._attach_busy_turn: bool = bool(attach_busy_turn)
        self._ack_sound: bool = bool(ack_sound)
        self._thinking = False
        self._steering = False
        self._speaking = False
        self._barge_in_event: asyncio.Event | None = None
        self._barge_in_interrupted = False
        self._just_barged_in = False
        self._led_guard_task: asyncio.Task | None = None
        self._led_lock = asyncio.Lock()
        self._led_epoch = 0
        self._thinking_sound_task: asyncio.Task | None = None
        self._thinking_pcm_cache: tuple[str, float, bytes] | None = None
        self._steer_task: asyncio.Task | None = None
        self._paused_media_on_enter: bool = False
        self._active_vad = None
        self._waiting_for_speech_start: bool = False
        self._proactive_suspended: bool = False

    @classmethod
    async def pause_media_if_playing(cls) -> bool:
        """Pause OH2P mediaplayer if currently playing (status == 1) so wakeup matches native XiaoAI UX."""
        speaker = get_speaker()
        if not speaker:
            return False
        try:
            out = await speaker.run_shell(
                "ubus -t 1 call mediaplayer player_get_play_status 2>/dev/null",
                timeout=1500,
            )
            out_str = str(out or "")
            # OH2P mediaplayer returns status: 1 when playing, 0 stopped, 2 paused
            if '"status": 1' in out_str or '"status":1' in out_str or '\"status\": 1' in out_str or '\"status\":1' in out_str:
                await speaker.run_shell("mphelper pause >/dev/null 2>&1", timeout=1500)
                cls._pending_paused_media = True
                logger.info("⏸️ 检测到音箱正在播放媒体，已自动暂停", module=cls.LOG_MODULE)
                return True
        except Exception as exc:
            logger.debug(f"pause_media_if_playing error: {exc}", module=cls.LOG_MODULE)
        return False

    async def _resume_media_if_paused(self):
        """Optionally resume media that Friday paused when entering conversation."""
        if not self._paused_media_on_enter:
            return
        self._paused_media_on_enter = False
        if not bool(self._cfg("auto_resume_media", True)):
            return
        speaker = get_speaker()
        if not speaker:
            return
        try:
            await speaker.run_shell("mphelper play >/dev/null 2>&1", timeout=1500)
            logger.info("▶️ 对话结束，已恢复此前暂停的媒体播放", module=self.LOG_MODULE)
        except Exception as exc:
            logger.debug(f"_resume_media_if_paused error: {exc}", module=self.LOG_MODULE)

    async def suspend_listening_for_tts(self):
        """Temporarily mute mic/native listening while a proactive announcement speaks."""
        self._proactive_suspended = True
        if self.uses_xiaoai_asr():
            await self._stop_xiaoai_native_listening()
            return
        vad = self._active_vad or get_vad()
        if vad:
            vad.pause()
        await self._stop_recording()

    async def resume_listening_after_tts(self):
        """Resume mic/native listening cleanly after a proactive announcement finishes."""
        self._proactive_suspended = False
        if not self.active:
            return
        if self.uses_xiaoai_asr():
            if self._xiaoai_asr_future and not self._xiaoai_asr_future.done():
                speaker = get_speaker()
                if speaker:
                    try:
                        await speaker.wake_up(awake=True, silent=True)
                        await self._set_led("listening")
                    except Exception as exc:
                        logger.debug(
                            f"Failed to resume XiaoAI native listening: {exc}",
                            module=self.LOG_MODULE,
                        )
            return
        await self._start_recording()
        vad = self._active_vad or get_vad()
        if vad and self._vad_future and not self._vad_future.done():
            try:
                if vad.stream:
                    vad.stream.clear_input()
            except Exception:
                pass
            vad.resume("speech")
            await self._set_led("listening")

    def is_thinking(self) -> bool:
        return self.active and self._thinking and not self._steering

    def is_speaking(self) -> bool:
        return self.active and self._speaking and not self._barge_in_interrupted

    async def _stop_pcm_player(self):
        """Close idling remote aplay so it cannot contend with miplayer on ALSA dmixer."""
        try:
            await open_xiaoai_server.stop_playing()
        except Exception as exc:
            logger.debug(f"stop_playing error: {exc}", module=self.LOG_MODULE)

    async def _play_notify(self):
        await super()._play_notify()
        await self._stop_pcm_player()

    async def _play_send_sound(self):
        await super()._play_send_sound()
        await self._stop_pcm_player()

    # ------------------------------------------------------------------
    # Soft periodic thinking sound (24kHz mono int16 PCM via open_xiaoai_server)
    # ------------------------------------------------------------------

    def _get_thinking_sound_config(self) -> dict:
        cfg = self._cfg("thinking_sound", {}) or {}
        if not isinstance(cfg, dict):
            return {"enabled": False}
        return cfg

    def _load_thinking_pcm(self) -> bytes | None:
        cfg = self._get_thinking_sound_config()
        if not cfg.get("enabled", False):
            return None
        path = str(cfg.get("path") or "").strip()
        if not path or not os.path.isfile(path):
            logger.warning(f"Thinking sound file missing: {path!r}", module=self.LOG_MODULE)
            return None
        try:
            volume = float(cfg.get("volume", 0.75))
        except (TypeError, ValueError):
            volume = 0.75
        volume = max(0.05, min(1.5, volume))

        if (
            self._thinking_pcm_cache is not None
            and self._thinking_pcm_cache[0] == path
            and self._thinking_pcm_cache[1] == volume
        ):
            return self._thinking_pcm_cache[2]

        pcm: bytes | None = None
        try:
            if path.lower().endswith(".wav"):
                with wave.open(path, "rb") as wf:
                    if (
                        wf.getnchannels() == 1
                        and wf.getsampwidth() == 2
                        and wf.getframerate() == self._PCM_SAMPLE_RATE
                    ):
                        pcm = wf.readframes(wf.getnframes())
            if pcm is None:
                pcm = subprocess.check_output(
                    [
                        "ffmpeg", "-v", "error", "-i", path,
                        "-f", "s16le", "-ac", "1", "-ar", str(self._PCM_SAMPLE_RATE), "-",
                    ],
                    stderr=subprocess.DEVNULL,
                )
        except Exception as exc:
            logger.warning(f"Failed to load thinking sound {path!r}: {exc}", module=self.LOG_MODULE)
            return None

        if not pcm:
            return None

        if abs(volume - 1.0) > 1e-3:
            samples = array.array("h")
            samples.frombytes(pcm)
            for i, s in enumerate(samples):
                v = int(s * volume)
                if v > 32767:
                    v = 32767
                elif v < -32768:
                    v = -32768
                samples[i] = v
            pcm = samples.tobytes()

        self._thinking_pcm_cache = (path, volume, pcm)
        dur = len(pcm) / self._PCM_BYTES_PER_SEC
        logger.info(
            f"🔔 Thinking sound ready: {os.path.basename(path)} ({dur:.2f}s, vol={volume:.2f})",
            module=self.LOG_MODULE,
        )
        return pcm

    def _has_thinking_sound(self) -> bool:
        return self._load_thinking_pcm() is not None

    async def _start_thinking_sound(self):
        await self._stop_thinking_sound()
        pcm = self._load_thinking_pcm()
        if not pcm:
            return
        cfg = self._get_thinking_sound_config()
        try:
            interval = float(cfg.get("interval_seconds", 4.0))
        except (TypeError, ValueError):
            interval = 4.0
        duration = len(pcm) / self._PCM_BYTES_PER_SEC
        gap = max(0.8, interval - duration)

        async def _loop():
            try:
                while self.active and self._thinking and not self._steering:
                    speaker = get_speaker()
                    if not speaker:
                        return
                    try:
                        await speaker.play(buffer=pcm)
                        await asyncio.sleep(duration)
                    finally:
                        await self._stop_pcm_player()
                    if not (self.active and self._thinking and not self._steering):
                        return
                    await asyncio.sleep(gap)
            except asyncio.CancelledError:
                await self._stop_pcm_player()
                raise
            except Exception as exc:
                logger.debug(f"Thinking sound loop error: {exc}", module=self.LOG_MODULE)
                await self._stop_pcm_player()

        self._thinking_sound_task = asyncio.create_task(_loop())

    async def _stop_thinking_sound(self):
        task = self._thinking_sound_task
        self._thinking_sound_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        await self._stop_pcm_player()

    # ------------------------------------------------------------------
    # Dynamic wake-word helpers (reads APP_CONFIG["wakeup"]["keywords"])
    # ------------------------------------------------------------------

    def _match_exit_keyword(self, text: str) -> str | None:
        """Match exit phrases cleanly (case-insensitive, word-boundary for ASCII, short-utterance guarded)."""
        cleaned = re.sub(r"[，。！？、,.!?~～]+", " ", text).strip()
        lowered = re.sub(r"\s+", " ", cleaned).lower()
        compact = lowered.replace(" ", "")
        if not compact:
            return None
        for kw in self.exit_keywords:
            k = str(kw).strip().lower()
            if not k:
                continue
            is_ascii = all(ord(ch) < 128 for ch in k)
            if is_ascii:
                # Exact phrase or standalone word(s) in a short exit utterance (avoids "however", "discover")
                if lowered == k or (len(lowered) <= len(k) + 8 and re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", lowered)):
                    return kw
            else:
                # Exact match, or contained in a short closing utterance (avoids "帮我停止那个服务")
                if compact == k or (k in compact and len(compact) <= 8):
                    return kw
        return None

    def _get_wake_phrases_and_prefixes(self) -> tuple[set[str], list[str]]:
        raw_keywords = ConfigManager.instance().get_app_config("wakeup.keywords", []) or []
        phrases: set[str] = set()
        prefixes: set[str] = set()
        for kw in raw_keywords:
            k = str(kw).strip().lower()
            if not k:
                continue
            phrases.add(k)
            prefixes.add(k)
            phrases.add(f"你好{k}")
            phrases.add(f"{k}你好")
            phrases.add(f"{k}同学")
            phrases.add(f"召唤{k}")
            phrases.add(f"{k}{k}")
            prefixes.add(f"你好{k}")
            prefixes.add(f"{k}你好")
            prefixes.add(f"{k}同学")
            prefixes.add(f"{k}{k}")
        sorted_prefixes = sorted(prefixes, key=len, reverse=True)
        return phrases, sorted_prefixes

    # ------------------------------------------------------------------
    # OH2P LED control
    # ------------------------------------------------------------------

    async def _set_led(self, state: str, *, expected_epoch: int | None = None, cmd_override: str | None = None):
        if state == "listening" and not self.uses_xiaoai_asr():
            state = "listening_local"
        cmd = cmd_override or self._LED_CMDS.get(state)
        if not cmd:
            return
        speaker = get_speaker()
        if not speaker:
            return
        async with self._led_lock:
            if expected_epoch is not None and expected_epoch != self._led_epoch:
                return
            if expected_epoch is None:
                self._led_epoch += 1
            try:
                await speaker.run_shell(cmd, timeout=2000)
            except Exception as exc:
                logger.debug(f"LED state={state} failed: {exc}", module=self.LOG_MODULE)

    def _cancel_led_guard(self):
        self._led_epoch += 1
        if self._led_guard_task and not self._led_guard_task.done():
            self._led_guard_task.cancel()
        self._led_guard_task = None

    async def _enter_thinking_led(self):
        """Light LED 2 and keep it alive if XiaoAI's delayed `wakeup.sh ready` runs `shut_led 2`."""
        self._cancel_led_guard()
        epoch = self._led_epoch
        await asyncio.sleep(0.15)
        if not self.active or not self._thinking or epoch != self._led_epoch:
            return
        await self._set_led("thinking", expected_epoch=epoch)

        async def _guard():
            try:
                for delay in (0.75, 0.9, 1.2):
                    await asyncio.sleep(delay)
                    if not (self.active and self._thinking and not self._steering and epoch == self._led_epoch):
                        return
                    await self._set_led(
                        "thinking",
                        expected_epoch=epoch,
                        cmd_override=self._LED_THINKING_CHECK_CMD,
                    )
            except asyncio.CancelledError:
                pass

        self._led_guard_task = asyncio.create_task(_guard())

    def stop(self):
        loop = self._loop
        was_active = self.active
        self._thinking = False
        self._steering = False
        self._speaking = False
        self._barge_in_interrupted = False
        self._just_barged_in = False
        if self._barge_in_event:
            self._barge_in_event.set()
        if self._thinking_sound_task and not self._thinking_sound_task.done():
            self._thinking_sound_task.cancel()
        self._thinking_sound_task = None
        self._cancel_led_guard()
        ClaudeManager.detach_foreground_waiter()
        super().stop()
        if was_active and loop and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self._stop_pcm_player(), loop)
                asyncio.run_coroutine_threadsafe(self._set_led("off"), loop)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Barge-in & Steer
    # ------------------------------------------------------------------

    async def handle_speaking_barge_in(self):
        """Immediately stop active TTS playback when user interrupts with wake word."""
        if not self.is_speaking():
            return
        self._barge_in_interrupted = True
        kws = get_kws()
        if kws:
            kws.pause()
        vad = get_vad()
        if vad:
            vad.pause()
        logger.info("🗣️ 播报中收到唤醒，立即打断播报进入插嘴收音", module=self.LOG_MODULE)
        # Stop recording immediately so the speaker's ALSA tail is never captured
        await self._stop_recording()
        speaker = get_speaker()
        if speaker:
            try:
                await speaker.run_shell(
                    "killall tts_play.sh miplayer 2>/dev/null; "
                    "mphelper pause >/dev/null 2>&1; "
                    "/bin/shut_led 3 2>/dev/null",
                    timeout=2000,
                )
            except Exception as exc:
                logger.debug(f"Barge-in stop TTS error: {exc}", module=self.LOG_MODULE)
        await self._stop_pcm_player()
        if self._barge_in_event:
            self._barge_in_event.set()

    async def handle_steer_wakeup(self):
        """Capture a mid-turn steer utterance while Claude keeps thinking in parallel."""
        if not self.active or not self._thinking or self._steering:
            return
        self._steering = True
        self._steer_task = asyncio.current_task()
        kws = get_kws()
        if kws:
            kws.pause()
        self._cancel_led_guard()
        await self._stop_thinking_sound()
        try:
            logger.info("🎯 思考中收到唤醒，进入 Steer 补充输入", module=self.LOG_MODULE)
            await self._stop_recording()
            await asyncio.sleep(0.18)
            await self._play_notify()
            await asyncio.sleep(0.10)
            await self._start_recording()
            await self._set_led("listening")

            steer_text = await self._capture_single_utterance(timeout_override=12)
            if not self.active or not self._thinking:
                logger.debug("Steer 捕获结束但主回合已完成，放弃注入", module=self.LOG_MODULE)
                return
            if steer_text:
                if ClaudeManager.is_likely_tts_echo(steer_text):
                    logger.info(f"🔇 Steer 丢弃疑似回声识别: {steer_text!r}", module=self.LOG_MODULE)
                    return
                await ClaudeManager.steer(steer_text)
                if not self._has_thinking_sound():
                    await self._play_send_sound()
                logger.info(f"🎯 Steer 已注入: {steer_text}", module=self.LOG_MODULE)
            else:
                logger.debug("Steer 未收到有效语音，继续等待原任务", module=self.LOG_MODULE)
        except asyncio.CancelledError:
            logger.debug("Steer 捕获被主回合回复取消（避免与播报重叠）", module=self.LOG_MODULE)
            return
        except Exception as exc:
            logger.warning(f"Steer capture failed: {exc}", module=self.LOG_MODULE)
        finally:
            self._steering = False
            if self._steer_task is asyncio.current_task():
                self._steer_task = None
            if self.active and self._thinking:
                await self._enter_thinking_led()
                await self._start_thinking_sound()
                if kws:
                    try:
                        kws.resume(cooldown_seconds=0.40)
                    except TypeError:
                        kws.resume()

    async def _capture_single_utterance(self, timeout_override: int | None = None) -> str | None:
        if self.uses_xiaoai_asr():
            speaker = get_speaker()
            if not speaker:
                return None
            wait_s = timeout_override or self.timeout
            deadline = self._loop.time() + wait_s
            while self.active:
                remaining = deadline - self._loop.time()
                if remaining <= 0:
                    return None
                self._xiaoai_asr_future = self._loop.create_future()
                try:
                    await speaker.wake_up(awake=True, silent=True)
                    await self._set_led("listening")
                    result = await asyncio.wait_for(self._xiaoai_asr_future, timeout=max(0.1, remaining))
                    if result == self.XIAOAI_ASR_TIMEOUT:
                        continue
                    return result
                except asyncio.TimeoutError:
                    return None
                finally:
                    self._xiaoai_asr_future = None
            return None

        vad = get_vad()
        if not vad:
            return None
        speech_bytes = await self._wait_for_speech(vad)
        if speech_bytes is None:
            return None
        text, _vp = await self._process_local_speech(speech_bytes, sample_rate=16000)
        return text or None

    # ------------------------------------------------------------------
    # Waiting for Claude reply (LED 2 + soft thinking sound + Steer)
    # ------------------------------------------------------------------

    async def _wait_with_steer_and_led(self, wait_coro):
        kws = get_kws()
        self._thinking = True
        notify_sec = int(self._cfg("thinking_notify_seconds", 0) or 0)
        use_sound = self._has_thinking_sound()

        led_task = asyncio.create_task(self._enter_thinking_led())
        if use_sound:
            await self._start_thinking_sound()
        if kws:
            try:
                kws.resume(cooldown_seconds=0.35)
            except TypeError:
                kws.resume()

        wait_task = asyncio.create_task(wait_coro)
        reassured = False
        try:
            while not wait_task.done():
                if not use_sound and notify_sec > 0 and not reassured:
                    done, _ = await asyncio.wait({wait_task}, timeout=notify_sec)
                    if done:
                        break
                    reassured = True
                    if self.active and not self._steering:
                        speaker = get_speaker()
                        if speaker:
                            async with ClaudeManager._get_tts_lock():
                                await self._set_led("speaking")
                                await speaker.play(text="还在处理中，稍等一下", blocking=True)
                            if self.active and self._thinking and not self._steering:
                                await self._set_led("thinking")
                else:
                    await wait_task
            return await wait_task
        finally:
            self._thinking = False
            await self._stop_thinking_sound()
            self._cancel_led_guard()
            if not led_task.done():
                led_task.cancel()
            if kws:
                kws.pause()
            # Ensure any in-flight Steer VAD capture is cancelled BEFORE TTS playback begins
            if self._steer_task and not self._steer_task.done():
                self._steer_task.cancel()
                try:
                    await self._steer_task
                except (asyncio.CancelledError, Exception):
                    pass
                self._steer_task = None

    async def _speak_reply_and_resume_listen(self, response: str, vad=None):
        if _is_silent_reply(response):
            await self._set_led("listening")
            return

        from core.utils.base import is_audio_input_enabled

        kws = get_kws()
        active_vad = vad or get_vad()
        if active_vad:
            active_vad.pause()

        local_audio_active = is_audio_input_enabled() and not self.uses_xiaoai_asr()
        barge_in_enabled = bool(self._cfg("barge_in_enabled", True)) and local_audio_active
        drain_s = max(0.15, float(self._cfg("post_tts_drain_seconds", 0.30)))
        barged_in = False

        async with ClaudeManager._get_tts_lock():
            ClaudeManager.record_spoken_text(str(response))
            await self._stop_pcm_player()

            if local_audio_active:
                if barge_in_enabled:
                    await self._start_recording()
                    if kws:
                        try:
                            kws.resume(cooldown_seconds=0.35)
                        except TypeError:
                            kws.resume()
                else:
                    if kws:
                        kws.pause()
                    await self._stop_recording()

            self._speaking = True
            self._barge_in_interrupted = False
            self._barge_in_event = asyncio.Event()
            await self._set_led("speaking")

            tts_task = asyncio.create_task(self._play_tts(str(response)))
            barge_task = asyncio.create_task(self._barge_in_event.wait())
            try:
                done, pending = await asyncio.wait(
                    {tts_task, barge_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if barge_task in done and self._barge_in_interrupted:
                    barged_in = True
                    if not tts_task.done():
                        tts_task.cancel()
                        try:
                            await tts_task
                        except (asyncio.CancelledError, Exception):
                            pass
                else:
                    barge_task.cancel()
                    try:
                        await barge_task
                    except asyncio.CancelledError:
                        pass
                    if tts_task in done:
                        try:
                            await tts_task
                        except Exception as exc:
                            logger.warning(f"TTS task error: {exc}", module=self.LOG_MODULE)
            finally:
                self._speaking = False
                self._barge_in_event = None
                if kws:
                    kws.pause()

            if not self.active:
                return

            if self._single_turn:
                await self._set_led("off")
                return

            # Anti-echo barrier without slow remote arecord kill/respawn:
            # VAD stays paused (unregistered from GlobalStream) during drain + notify chime,
            # then buffer is flushed cleanly so listening starts immediately with 0ms startup lag.
            self._just_barged_in = barged_in
            if active_vad:
                active_vad.pause()
            if local_audio_active and not barge_in_enabled:
                await self._start_recording()
            await asyncio.sleep(drain_s)
            await self._play_notify()
            await asyncio.sleep(0.10)
            if active_vad and getattr(active_vad, "stream", None):
                try:
                    active_vad.stream.clear_input()
                except Exception:
                    pass

        if vad is not None:
            try:
                if vad.stream:
                    vad.stream.clear_input()
            except Exception:
                pass
            await self._wait_for_silence(vad)
        if not self.uses_xiaoai_asr():
            await self._set_led("listening")

    async def _conversation_loop(self):
        # Inherit paused-media flag if before_wakeup/harness paused media, else check now
        if self.__class__._pending_paused_media:
            self._paused_media_on_enter = True
            self.__class__._pending_paused_media = False
        else:
            if await self.__class__.pause_media_if_playing():
                self._paused_media_on_enter = True
                self.__class__._pending_paused_media = False

        vad = get_vad()
        if vad:
            vad.pause()

        try:
            # Fast-path: one-sentence Harness dispatch (or Steer re-attach) without waiting for "我在" + Turn 1 speech
            if self._attach_busy_turn or self._initial_utterance:
                if self._ack_sound and not self._has_thinking_sound():
                    await self._play_notify()
                if self._attach_busy_turn:
                    self._attach_busy_turn = False
                    response = await self._wait_with_steer_and_led(
                        ClaudeManager.wait_active_turn()
                    )
                    if not self.active:
                        await self._set_led("off")
                        return
                    if response is None:
                        async with ClaudeManager._get_tts_lock():
                            await self._set_led("speaking")
                            speaker = get_speaker()
                            if speaker:
                                await speaker.play(text="抱歉，我刚才没反应过来，你可以再说一遍")
                    else:
                        await self._speak_reply_and_resume_listen(response, vad=None)
                    if self._single_turn or not self.active:
                        await self._set_led("off")
                        return
                else:
                    first_text = self._initial_utterance
                    self._initial_utterance = None
                    first_res = await self._dispatch_utterance(first_text, vad=None)
                    if first_res == "exit":
                        if self.active:
                            async with ClaudeManager._get_tts_lock():
                                if self.active:
                                    await self._stop_recording()
                                    await self._set_led("speaking")
                                    await self._call_after_wakeup()
                                    await asyncio.sleep(0.25)
                                    await self._start_recording()
                        await self._set_led("off")
                        return
                    if first_res == "error" or self._single_turn or not self.active:
                        await self._set_led("off")
                        return
            else:
                # Standard entry after "我在": brief acoustic drain + ready chime before listening
                await asyncio.sleep(0.15)
                await self._play_notify()
                await asyncio.sleep(0.10)
                if vad and getattr(vad, "stream", None):
                    try:
                        vad.stream.clear_input()
                    except Exception:
                        pass
                logger.debug("Ready to listen (entering turn loop)", module=self.LOG_MODULE)

            while self.active:
                if self.uses_xiaoai_asr():
                    result = await self._run_one_turn_with_xiaoai_asr()
                else:
                    result = await self._run_one_turn_with_local_asr()
                if result == "timeout":
                    # 方案 B: 连续对话静音超时后直接静默退出，不再播报告别语
                    if self.uses_xiaoai_asr():
                        await self._stop_xiaoai_native_listening()
                    await self._set_led("off")
                    break
                elif result == "exit":
                    if self.uses_xiaoai_asr():
                        await self._stop_xiaoai_native_listening()
                    if self.active:
                        async with ClaudeManager._get_tts_lock():
                            if self.active:
                                await self._stop_recording()
                                await self._set_led("speaking")
                                await self._call_after_wakeup()
                                await asyncio.sleep(0.25)
                                await self._start_recording()
                    await self._set_led("off")
                    break
                elif result == "error":
                    await self._set_led("off")
                    break
        finally:
            await self._resume_media_if_paused()

    async def _dispatch_utterance(self, text: str, vad=None) -> str:
        cleaned = text.strip().strip("，。！？,.!? ")
        lowered = cleaned.lower()
        bare_phrases, prefixes = self._get_wake_phrases_and_prefixes()
        if not cleaned or lowered in bare_phrases:
            logger.info(f"Ignoring bare wake phrase during active listening: {text!r}", module=self.LOG_MODULE)
            await self._play_notify()
            return "continue"

        if ClaudeManager.is_likely_tts_echo(text):
            logger.info(f"🔇 丢弃疑似音箱回声识别: {text!r}", module=self.LOG_MODULE)
            return "continue"
        for prefix in prefixes:
            if lowered.startswith(prefix):
                rest = cleaned[len(prefix):].lstrip("，。！？,.!? ")
                if rest:
                    text = rest
                break

        matched_exit = self._match_exit_keyword(text)
        if matched_exit:
            logger.info(f"Exit keyword: {matched_exit} (utterance={text!r})", module=self.LOG_MODULE)
            return "exit"

        from core.services.audio.speaker_id import VoiceprintService

        matched_enroll = VoiceprintService.match_enroll_keyword(text)
        if matched_enroll:
            if self.uses_xiaoai_asr():
                await self._speak_system_prompt(
                    "当前是小爱原厂语音模式，声纹功能仅在本地识别模式下可用。",
                    vad=None,
                )
                return "continue"
            logger.info(f"🪪 触发声纹录入指令: {matched_enroll!r}", module=self.LOG_MODULE)
            await self._run_voiceprint_enrollment(vad)
            return "continue"

        matched_vp_test = VoiceprintService.match_test_keyword(text)
        if matched_vp_test:
            if self.uses_xiaoai_asr():
                await self._speak_system_prompt(
                    "当前是小爱原厂语音模式，声纹功能仅在本地识别模式下可用。",
                    vad=None,
                )
                return "continue"
            logger.info(f"🪪 触发声纹测试指令: {matched_vp_test!r}", module=self.LOG_MODULE)
            await self._run_voiceprint_test(vad)
            return "continue"

        matched_vp_reset = VoiceprintService.match_reset_keyword(text)
        if matched_vp_reset:
            logger.info(f"🪪 触发声纹清空指令: {matched_vp_reset!r}", module=self.LOG_MODULE)
            removed = VoiceprintService.reset_all()
            msg = (
                "已清空已录入的声纹，现在恢复为不限声纹模式。"
                if removed > 0
                else "当前还没有录入过声纹。"
            )
            await self._speak_system_prompt(msg, vad=vad)
            return "continue"

        was_barge_in = self._just_barged_in
        self._just_barged_in = False
        use_thinking_sound = self._has_thinking_sound()

        if ClaudeManager.is_busy():
            logger.info(f"🎯 Claude 正在执行中，自动以 Steer 方式注入: {text}", module=self.LOG_MODULE)
            await ClaudeManager.steer(text)
            if not use_thinking_sound:
                await self._play_send_sound()
            response = await self._wait_with_steer_and_led(ClaudeManager.wait_active_turn())
        else:
            full_text = text
            if was_barge_in:
                full_text = f"[用户刚才打断了你的播报，补充/插嘴道] {text}"
            if self.backend._rule_prompt:
                full_text = full_text + "\n" + self.backend._rule_prompt
            run_id = await self.backend._send_and_track(full_text)
            if not use_thinking_sound:
                await self._play_send_sound()
            if not run_id:
                response = None
            else:
                response = await self._wait_with_steer_and_led(
                    self.backend._wait_response(run_id)
                )

        if not self.active:
            return "exit"

        if response is None:
            logger.warning(f"No response from {self.BACKEND_NAME}", module=self.LOG_MODULE)
            async with ClaudeManager._get_tts_lock():
                await self._set_led("speaking")
                speaker = get_speaker()
                if speaker:
                    await speaker.play(text="抱歉，我刚才没反应过来，你可以再说一遍")
            await self._set_led("listening")
            return "continue"

        await self._speak_reply_and_resume_listen(response, vad=vad)
        return "continue"

    async def _run_one_turn_with_xiaoai_asr(self) -> str:
        speaker = get_speaker()
        if not speaker:
            logger.error("Speaker not available", module=self.LOG_MODULE)
            return "error"

        deadline = self._loop.time() + self.timeout
        text = None
        while self.active:
            remaining = deadline - self._loop.time()
            if remaining <= 0:
                logger.info("XiaoAI native ASR hit outer wait timeout", module=self.LOG_MODULE)
                return "timeout"

            self._xiaoai_asr_future = self._loop.create_future()
            try:
                wait_seconds = max(0.1, remaining)
                logger.debug(
                    f"Triggering XiaoAI native ASR, waiting up to {wait_seconds:.1f}s",
                    module=self.LOG_MODULE,
                )
                await speaker.wake_up(awake=True, silent=True)
                await self._set_led("listening")
                result = await asyncio.wait_for(
                    self._xiaoai_asr_future,
                    timeout=wait_seconds,
                )
                if result == self.XIAOAI_ASR_TIMEOUT:
                    logger.debug(
                        "XiaoAI native ASR ended without speech (native timeout), retrying",
                        module=self.LOG_MODULE,
                    )
                    continue
                text = result
                break
            except asyncio.TimeoutError:
                logger.info("XiaoAI native ASR hit outer wait timeout", module=self.LOG_MODULE)
                return "timeout"
            finally:
                self._xiaoai_asr_future = None

        if text is None:
            return "timeout"
        return await self._dispatch_utterance(text, vad=None)

    async def _wait_for_speech(self, vad) -> bytes | None:
        """Two-phase VAD wait: timeout applies to speech START; once speaking, allow up to 60s."""
        from core.wakeup_session import EventManager

        speech_started = asyncio.Event()
        self._active_vad = vad
        self._waiting_for_speech_start = True
        self._vad_future = self._loop.create_future()
        recording_frames: list[bytes] = []
        is_recording = False

        original_on_speech = EventManager.on_speech
        original_on_silence = EventManager.on_silence

        def _on_speech_hook(speech_buffer: bytes):
            nonlocal is_recording
            recording_frames.append(speech_buffer)
            is_recording = True
            self._loop.call_soon_threadsafe(speech_started.set)
            logger.debug(f"VAD speech detected, buffer size: {len(speech_buffer)}", module=self.LOG_MODULE)
            vad.resume("silence", clear_buffer=False)

        def _on_silence_hook():
            nonlocal is_recording
            is_recording = False
            logger.debug("VAD detected silence, stop recording", module=self.LOG_MODULE)
            if self._vad_future and not self._vad_future.done():
                self._loop.call_soon_threadsafe(
                    self._vad_future.set_result, b"".join(recording_frames)
                )

        _orig_handle_speech = vad._handle_speech_frame
        _orig_handle_silence = vad._handle_silence_frame

        def _recording_speech_frame(frames):
            if is_recording:
                recording_frames.append(bytes(frames))
            _orig_handle_speech(frames)

        def _recording_silence_frame(frames):
            if is_recording:
                recording_frames.append(bytes(frames))
            _orig_handle_silence(frames)

        EventManager.on_speech = _on_speech_hook
        EventManager.on_silence = _on_silence_hook
        vad._handle_speech_frame = _recording_speech_frame
        vad._handle_silence_frame = _recording_silence_frame

        try:
            vad.resume("speech")
            try:
                await asyncio.wait_for(speech_started.wait(), timeout=self.timeout)
            except asyncio.TimeoutError:
                logger.info(f"⌛ 本地 VAD 等待超时 ({self.timeout}s 未检测到有效说话声)", module=self.LOG_MODULE)
                vad.pause()
                return None

            try:
                return await asyncio.wait_for(self._vad_future, timeout=60)
            except asyncio.TimeoutError:
                logger.info("⌛ 单句说话超过 60s 上限，截断并提交识别", module=self.LOG_MODULE)
                vad.pause()
                return b"".join(recording_frames) or None
        finally:
            vad.pause()
            EventManager.on_speech = original_on_speech
            EventManager.on_silence = original_on_silence
            vad._handle_speech_frame = _orig_handle_speech
            vad._handle_silence_frame = _orig_handle_silence
            self._vad_future = None
            self._active_vad = None
            self._waiting_for_speech_start = False

    async def _process_local_speech(
        self,
        speech_bytes: bytes,
        *,
        sample_rate: int = 16000,
        skip_voiceprint: bool = False,
    ) -> tuple[str | None, dict | None]:
        """Run GTCRN denoising -> CAM++ speaker verification -> ASR in worker threads."""
        from core.services.audio.asr import ASRService
        from core.services.audio.denoiser import SpeechDenoiser
        from core.services.audio.speaker_id import VoiceprintService

        clean_bytes = await asyncio.to_thread(
            SpeechDenoiser.denoise_pcm, speech_bytes, sample_rate
        )

        vp_result = None
        if not skip_voiceprint:
            vp_result = await asyncio.to_thread(
                VoiceprintService.verify, clean_bytes, sample_rate
            )
            if not vp_result.get("allowed", True):
                logger.info(
                    f"🛡️ 声纹拦截非主人语音 "
                    f"(score={vp_result.get('score')}, 阈值={vp_result.get('threshold')}, "
                    f"时长={vp_result.get('duration_s')}s, 匹配对象={vp_result.get('speaker')})",
                    module=self.LOG_MODULE,
                )
                return None, vp_result
            if vp_result.get("reason") in ("verified", "observe_match", "observe_reject"):
                logger.info(
                    f"🪪 声纹校验 [{vp_result.get('reason')}] "
                    f"score={vp_result.get('score')} (mean={vp_result.get('mean_score')}, "
                    f"max={vp_result.get('max_sample_score')}, 阈值={vp_result.get('threshold')}, "
                    f"speaker={vp_result.get('speaker')})",
                    module=self.LOG_MODULE,
                )

        text = await asyncio.to_thread(ASRService.asr, clean_bytes, sample_rate)
        return (text or None), vp_result

    async def _speak_system_prompt(
        self,
        text: str,
        vad=None,
        *,
        play_ready_chime: bool = False,
        stand_alone: bool = False,
    ) -> None:
        """Speak a system prompt with warm mic + clean acoustic drain + optional ready chime."""
        speaker = get_speaker()
        if not speaker or not text:
            return
        kws = get_kws()
        active_vad = vad or get_vad()
        async with ClaudeManager._get_tts_lock():
            if not stand_alone and not self.active:
                return
            if kws:
                kws.pause()
            if active_vad:
                active_vad.pause()
            await self._stop_pcm_player()
            await self._set_led("speaking")
            try:
                await speaker.play(text=text, blocking=True)
            finally:
                ClaudeManager.record_spoken_text(text)
                drain_s = max(0.18, float(self._cfg("post_tts_drain_seconds", 0.30)))
                await asyncio.sleep(drain_s)
                if play_ready_chime and (stand_alone or self.active):
                    await self._play_notify()
                    await asyncio.sleep(0.10)
                if active_vad and getattr(active_vad, "stream", None):
                    try:
                        active_vad.stream.clear_input()
                    except Exception:
                        pass
                if stand_alone or self.active:
                    await self._set_led("listening")
                else:
                    await self._set_led("off")

    async def _run_voiceprint_test(self, vad=None, *, stand_alone: bool = False) -> dict:
        """Interactive live voiceprint verification with explicit spoken pass/fail + score."""
        from core.services.audio.denoiser import SpeechDenoiser
        from core.services.audio.speaker_id import VoiceprintService

        active_vad = vad or get_vad()
        status = VoiceprintService.get_status()
        if not status.get("has_enrolled"):
            await self._speak_system_prompt(
                "当前还没有录入声纹，现在是不限声纹模式。你可以说录入声纹开始注册。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
            return {"ok": False, "reason": "no_enrolled_speakers"}

        if not active_vad or self.uses_xiaoai_asr():
            await self._speak_system_prompt(
                "当前不是本地录音模式，无法测试声纹。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
            return {"ok": False, "reason": "not_local_asr"}

        await self._speak_system_prompt(
            "开始声纹测试，叮一声后请随便对我说一句完整的话。",
            vad=active_vad,
            play_ready_chime=True,
            stand_alone=stand_alone,
        )
        speech_bytes = await self._wait_for_speech(active_vad)
        if not stand_alone and not self.active:
            return {"ok": False, "reason": "aborted"}
        if speech_bytes is None:
            await self._speak_system_prompt(
                "没有听到说话声，声纹测试已结束。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
            return {"ok": False, "reason": "timeout"}

        dur_s = len(speech_bytes) / (16000 * 2)
        clean_bytes = await asyncio.to_thread(SpeechDenoiser.denoise_pcm, speech_bytes, 16000)
        res = await asyncio.to_thread(VoiceprintService.verify, clean_bytes, 16000)
        score = res.get("score")
        threshold = res.get("threshold")
        reason = res.get("reason")
        logger.info(f"🪪 声纹实测结果 (时长={dur_s:.1f}s): {res}", module=self.LOG_MODULE)

        if reason == "too_short":
            await self._speak_system_prompt(
                f"刚才那句太短，只录到{dur_s:.1f}秒，请说一句长一点的话再测。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
        elif score is not None and res.get("matched"):
            await self._speak_system_prompt(
                f"测试通过！识别为主人，相似度{score:.2f}，高于阈值{threshold:.2f}。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
        elif score is not None:
            await self._speak_system_prompt(
                f"测试未通过，相似度{score:.2f}，低于阈值{threshold:.2f}。可以调低阈值或说重新录入声纹。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
        else:
            await self._speak_system_prompt(
                "声纹特征提取失败，请稍微靠近音箱再测一次。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
        return {"ok": bool(res.get("matched")), "result": res}

    async def _run_voiceprint_enrollment(self, vad=None, *, stand_alone: bool = False) -> dict:
        """Interactive multi-phrase voiceprint enrollment with clear per-step pass/fail feedback + live self-test."""
        from core.services.audio.asr import ASRService
        from core.services.audio.denoiser import SpeechDenoiser
        from core.services.audio.speaker_id import VoiceprintService

        active_vad = vad or get_vad()
        if not active_vad or self.uses_xiaoai_asr():
            await self._speak_system_prompt(
                "当前不是本地录音模式，暂时无法录入声纹。",
                vad=active_vad,
                stand_alone=stand_alone,
            )
            return {"ok": False, "reason": "not_local_asr"}

        phrases = VoiceprintService.get_enroll_phrases()
        required = VoiceprintService.get_enroll_samples_required()
        while len(phrases) < required:
            phrases.append(phrases[-1])
        phrases = phrases[:required]

        speaker_name = VoiceprintService.get_default_speaker()
        VoiceprintService.set_enrollment_state(
            active=True,
            step=0,
            total=required,
            status="starting",
            last_message="开始录入主人声纹",
        )
        try:
            await self._speak_system_prompt(
                f"好的，开始录入主人声纹，一共{required}句。每句听见叮一声后再开口，说完我会告诉你有没有通过。",
                vad=active_vad,
                stand_alone=stand_alone,
            )

            embeddings = []
            for idx, phrase in enumerate(phrases, start=1):
                if not stand_alone and not self.active:
                    VoiceprintService.set_enrollment_state(
                        active=False, step=idx - 1, total=required, status="cancelled", last_message="对话已结束"
                    )
                    return {"ok": False, "reason": "aborted"}

                collected = False
                for attempt in range(3):
                    if not stand_alone and not self.active:
                        return {"ok": False, "reason": "aborted"}
                    VoiceprintService.set_enrollment_state(
                        active=True,
                        step=idx,
                        total=required,
                        status="listening",
                        last_message=f"等待第 {idx}/{required} 句 (第 {attempt + 1} 次尝试)",
                    )
                    if attempt == 0:
                        prefix = "" if idx == 1 else f"第{idx - 1}句通过！"
                        prompt = f"{prefix}第{idx}句，请说：{phrase}"
                    else:
                        prompt = f"请再说一遍第{idx}句：{phrase}"

                    await self._speak_system_prompt(
                        prompt,
                        vad=active_vad,
                        play_ready_chime=True,
                        stand_alone=stand_alone,
                    )
                    speech_bytes = await self._wait_for_speech(active_vad)
                    if not stand_alone and not self.active:
                        return {"ok": False, "reason": "aborted"}
                    if speech_bytes is None:
                        VoiceprintService.set_enrollment_state(
                            active=False, step=idx - 1, total=required, status="timeout", last_message=f"第 {idx} 句等待超时"
                        )
                        await self._speak_system_prompt(
                            f"第{idx}句等待超时，声纹录入已取消。",
                            vad=active_vad,
                            stand_alone=stand_alone,
                        )
                        return {"ok": False, "reason": "timeout"}

                    dur_s = len(speech_bytes) / (16000 * 2)
                    clean_bytes = await asyncio.to_thread(
                        SpeechDenoiser.denoise_pcm, speech_bytes, 16000
                    )

                    # Allow user to cancel enrollment by saying "取消"/"退出"
                    if dur_s <= 2.2:
                        heard = await asyncio.to_thread(ASRService.asr, clean_bytes, 16000)
                        heard_clean = (heard or "").strip().strip("，。！？,.!? ")
                        if heard_clean in ("取消", "取消录入", "不录了", "退出", "退下"):
                            VoiceprintService.set_enrollment_state(
                                active=False, step=idx - 1, total=required, status="cancelled", last_message="用户主动取消"
                            )
                            await self._speak_system_prompt(
                                "好的，已取消声纹录入。",
                                vad=active_vad,
                                stand_alone=stand_alone,
                            )
                            return {"ok": False, "reason": "user_cancelled"}

                    if dur_s < 1.0:
                        msg = f"第 {idx} 句声音过短 ({dur_s:.1f}s)"
                        logger.info(f"🪪 声纹录入{msg}，提示重录", module=self.LOG_MODULE)
                        VoiceprintService.set_enrollment_state(
                            active=True, step=idx, total=required, status="retry", last_message=msg
                        )
                        if attempt < 2:
                            await self._speak_system_prompt(
                                f"第{idx}句没通过，只录到{dur_s:.1f}秒，太短了，请完整慢一点说。",
                                vad=active_vad,
                                stand_alone=stand_alone,
                            )
                        continue

                    emb = await asyncio.to_thread(
                        VoiceprintService.extract_embedding, clean_bytes, 16000
                    )
                    if emb is None:
                        msg = f"第 {idx} 句声纹向量提取失败"
                        logger.warning(f"🪪 声纹录入{msg}", module=self.LOG_MODULE)
                        VoiceprintService.set_enrollment_state(
                            active=True, step=idx, total=required, status="retry", last_message=msg
                        )
                        if attempt < 2:
                            await self._speak_system_prompt(
                                f"第{idx}句没通过，声音不够清晰，请靠近一点重说。",
                                vad=active_vad,
                                stand_alone=stand_alone,
                            )
                        continue

                    embeddings.append(emb)
                    msg = f"第 {idx}/{required} 句录入通过 (时长={dur_s:.1f}s)"
                    logger.info(f"🪪 声纹录入进度: {msg}", module=self.LOG_MODULE)
                    VoiceprintService.set_enrollment_state(
                        active=True, step=idx, total=required, status="passed_step", last_message=msg
                    )
                    collected = True
                    break

                if not collected:
                    VoiceprintService.set_enrollment_state(
                        active=False, step=idx - 1, total=required, status="failed", last_message=f"第 {idx} 句多次失败"
                    )
                    await self._speak_system_prompt(
                        f"第{idx}句连续3次没有录入成功，声纹录入已取消，你可以稍后再试。",
                        vad=active_vad,
                        stand_alone=stand_alone,
                    )
                    return {"ok": False, "reason": f"step_{idx}_failed"}

            try:
                info = await asyncio.to_thread(
                    VoiceprintService.enroll_samples,
                    speaker_name,
                    embeddings,
                    replace=True,
                )
            except Exception as exc:
                logger.error(f"🪪 声纹保存失败: {exc}", module=self.LOG_MODULE)
                VoiceprintService.set_enrollment_state(
                    active=False, step=required, total=required, status="error", last_message=f"保存失败: {exc}"
                )
                await self._speak_system_prompt(
                    "声纹保存时出了点问题，请查看日志后重试。",
                    vad=active_vad,
                    stand_alone=stand_alone,
                )
                return {"ok": False, "reason": str(exc)}

            intra = info.get("avg_intra_sim")
            logger.info(f"🪪 主人声纹录入完成: {info}", module=self.LOG_MODULE)
            if isinstance(intra, float):
                quality = "质量很好" if intra >= 0.60 else ("质量正常" if intra >= 0.45 else "一致性偏低，建议后续重录")
                summary = f"第{required}句通过！全部{required}句声纹已保存，一致性{intra:.2f}，{quality}。"
            else:
                summary = f"第{required}句通过！全部{required}句声纹已保存。"

            # Immediate Step 4 live self-test so the user knows FOR SURE it passes!
            VoiceprintService.set_enrollment_state(
                active=True,
                step=required,
                total=required,
                status="verifying",
                last_message="正在进行实测验证",
            )
            await self._speak_system_prompt(
                f"{summary}现在马上做一次验证测试，叮一声后请随便对我说一句完整的话。",
                vad=active_vad,
                play_ready_chime=True,
                stand_alone=stand_alone,
            )
            test_bytes = await self._wait_for_speech(active_vad)
            verify_res = None
            if test_bytes is not None and (stand_alone or self.active):
                clean_test = await asyncio.to_thread(SpeechDenoiser.denoise_pcm, test_bytes, 16000)
                verify_res = await asyncio.to_thread(VoiceprintService.verify, clean_test, 16000)
                score = verify_res.get("score")
                threshold = verify_res.get("threshold")
                logger.info(f"🪪 录入后实测验证: {verify_res}", module=self.LOG_MODULE)
                if score is not None and verify_res.get("matched"):
                    final_msg = f"验证通过！成功识别为主人，相似度{score:.2f}，高于阈值{threshold:.2f}，声纹已生效。"
                elif score is not None:
                    final_msg = f"声纹已保存，但刚才验证相似度只有{score:.2f}，低于阈值{threshold:.2f}。可以调低阈值或稍后重录。"
                else:
                    final_msg = "声纹已保存并生效，随时可以说测试声纹来验证效果。"
                await self._speak_system_prompt(final_msg, vad=active_vad, stand_alone=stand_alone)
            else:
                final_msg = "声纹已保存并生效，随时可以说测试声纹来验证效果。"
                if stand_alone or self.active:
                    await self._speak_system_prompt(final_msg, vad=active_vad, stand_alone=stand_alone)

            VoiceprintService.set_enrollment_state(
                active=False,
                step=required,
                total=required,
                status="completed",
                last_message=final_msg,
            )
            return {"ok": True, "info": info, "verify": verify_res}
        finally:
            if stand_alone:
                await self._set_led("off")
                kws = get_kws()
                if kws:
                    try:
                        kws.resume(cooldown_seconds=0.8)
                    except TypeError:
                        kws.resume()

    async def start_standalone_voiceprint_enrollment(self) -> dict:
        """Start interactive voice enrollment directly from HTTP API (no wake word needed)."""
        if self.active:
            return {"ok": False, "error": "Conversation is currently active; say 录入声纹 directly."}
        self._loop = asyncio.get_running_loop()
        kws = get_kws()
        if kws:
            kws.pause()
        return await self._run_voiceprint_enrollment(get_vad(), stand_alone=True)

    async def _run_one_turn_with_local_asr(self) -> str:
        vad = get_vad()
        if not vad:
            logger.error("VAD not available", module=self.LOG_MODULE)
            return "error"

        await self._set_led("listening")
        speech_bytes = await self._wait_for_speech(vad)
        if speech_bytes is None:
            return "timeout"

        dur_s = len(speech_bytes) / (16000 * 2)
        text, vp = await self._process_local_speech(speech_bytes, sample_rate=16000)
        if vp is not None and not vp.get("allowed", True):
            return "continue"

        logger.info(f"🎤 本地 ASR ({dur_s:.1f}s): {text!r}", module=self.LOG_MODULE)
        if not text:
            return "continue"
        return await self._dispatch_utterance(text, vad=vad)
