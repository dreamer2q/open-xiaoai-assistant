"""Config-driven startup & online status announcement service.

Replaces the legacy hardcoded Rust "已连接" prompt with a product-grade,
context-aware announcement engine driven by APP_CONFIG["assistant"] and
APP_CONFIG["startup"]:

  - Dynamic template variables ({name}, {greeting}, {backend}, {model},
    {asr}, {wake_word}, {session_state}, {health}, {degraded_detail},
    {peer_ip}, {is_reconnect}, {time_spoken})
  - Optional custom sync/async callback: APP_CONFIG["startup"]["on_connected"](ctx)
  - Fast live health probes (LLM gateway TCP reachability, workspace, ASR)
  - Quiet-hours awareness (silent / chime / speak)
  - Reconnect storm suppression (skip TTS for brief Wi-Fi drops)
  - Clean ALSA handoff (optional PCM chime -> stop_playing -> TTS + OH2P LED 3)
  - 100% backwards-compatible fallback to "已连接" when APP_CONFIG["startup"]
    is not configured.
"""

import array
import asyncio
import datetime
import inspect
import os
import subprocess
import time
import wave
from typing import Any

import open_xiaoai_server

from core.ref import get_app, get_speaker
from core.utils.config import ConfigManager
from core.utils.logger import logger


class _SafeFormatDict(dict):
    """dict subclass that renders unknown template keys as empty strings."""

    def __missing__(self, key: str) -> str:
        return ""


def _parse_host_port(addr: str) -> tuple[str, int] | None:
    if not addr or not isinstance(addr, str):
        return None
    raw = addr.strip()
    if "://" in raw:
        raw = raw.split("://", 1)[1]
    raw = raw.split("/", 1)[0]
    if ":" not in raw:
        return None
    host, port_str = raw.rsplit(":", 1)
    try:
        return (host.strip() or "127.0.0.1", int(port_str.strip()))
    except ValueError:
        return None


def _friendly_model_name(raw_model: str, default_label: str = "Claude") -> str:
    """Convert raw model slugs into natural short spoken names."""
    if not raw_model:
        return default_label
    m = raw_model.strip().lower()
    if "/" in m:
        m = m.rsplit("/", 1)[1]
    if "sonnet" in m:
        return "Claude Sonnet"
    if "opus" in m:
        return "Claude Opus"
    if "haiku" in m:
        return "Claude Haiku"
    if "deepseek" in m:
        return "DeepSeek Flash" if "flash" in m else "DeepSeek"
    if "gemini" in m:
        if "hydrogen" in m:
            return "Gemini Hydrogen"
        if "flash" in m:
            return "Gemini Flash"
        return "Gemini"
    if "gpt" in m:
        return "GPT"
    if "qwen" in m:
        return "通义千问"
    return raw_model.rsplit("/", 1)[-1].replace("-", " ").replace("_", " ")


def _time_greeting(hour: int) -> str:
    if 5 <= hour < 9:
        return "早上好"
    if 9 <= hour < 12:
        return "上午好"
    if 12 <= hour < 14:
        return "中午好"
    if 14 <= hour < 18:
        return "下午好"
    if 18 <= hour < 23:
        return "晚上好"
    return "夜深了"


def _is_in_quiet_hours(quiet_hours: tuple[int, int] | list[int] | None, now: datetime.datetime | None = None) -> bool:
    if not quiet_hours or len(quiet_hours) != 2:
        return False
    try:
        start_h, end_h = int(quiet_hours[0]), int(quiet_hours[1])
    except (TypeError, ValueError):
        return False
    if start_h == end_h:
        return False
    hour = (now or datetime.datetime.now()).hour
    if start_h > end_h:
        return hour >= start_h or hour < end_h
    return start_h <= hour < end_h


class StartupAnnouncer:
    """Manages online/startup announcement lifecycle for the connected speaker."""

    LOG_MODULE = "Startup"
    _PCM_SAMPLE_RATE = 24000
    _PCM_BYTES_PER_SEC = _PCM_SAMPLE_RATE * 2

    _lock: asyncio.Lock | None = None
    _pending_task: asyncio.Task | None = None
    _pcm_cache: tuple[str, float, bytes] | None = None
    _last_announced_at: float = 0.0
    _last_announcement_text: str = ""
    _last_action: str = ""

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    def _get_startup_config(cls) -> tuple[bool, dict[str, Any]]:
        """Return (is_configured, startup_cfg_dict)."""
        cfg = ConfigManager.instance().get_app_config("startup", None)
        if isinstance(cfg, dict):
            return True, cfg
        return False, {}

    @classmethod
    def _get_quiet_hours(cls, startup_cfg: dict[str, Any]) -> tuple[int, int]:
        qh = startup_cfg.get("quiet_hours")
        if not qh:
            qh = ConfigManager.instance().get_app_config("claude.heartbeat.quiet_hours", [23, 8])
        if isinstance(qh, (list, tuple)) and len(qh) == 2:
            try:
                return (int(qh[0]), int(qh[1]))
            except (TypeError, ValueError):
                pass
        return (23, 8)

    @classmethod
    async def _tcp_reachable(cls, host: str, port: int, timeout: float = 0.6) -> bool:
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port),
                timeout=timeout,
            )
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return True
        except Exception:
            return False

    @classmethod
    def _detect_primary_backend(cls) -> tuple[str, str]:
        """Return (backend_key, spoken_backend_label)."""
        app = get_app()
        if app is not None:
            if getattr(app, "_enable_claude", False):
                return ("claude", "Claude")
            if getattr(app, "_enable_openclaw", False):
                return ("openclaw", "OpenClaw")
            if getattr(app, "_enable_openai", False):
                return ("openai", "OpenAI")
            if getattr(app, "_enable_qwenpaw", False):
                return ("qwenpaw", "QwenPaw")
            if getattr(app, "_enable_xiaozhi", False):
                return ("xiaozhi", "小智")
        return ("xiaoai", "小爱")

    @classmethod
    async def build_context(
        cls,
        *,
        peer_addr: str = "",
        is_reconnect: bool = False,
        offline_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Collect fast real-time runtime & health context for startup announcement."""
        cm = ConfigManager.instance()
        assistant_cfg = cm.get_app_config("assistant", {}) or {}
        _, startup_cfg = cls._get_startup_config()

        name = str(assistant_cfg.get("name", "")).strip() or "智能助手"
        now = datetime.datetime.now()
        greeting = _time_greeting(now.hour)
        time_spoken = f"{now.hour}点{now.minute:02d}分"

        backend_key, backend_label = cls._detect_primary_backend()

        wakeup_keywords = cm.get_app_config("wakeup.keywords", []) or []
        wake_word = (
            str(wakeup_keywords[0]).strip()
            if wakeup_keywords and isinstance(wakeup_keywords[0], str)
            else "小爱同学"
        )

        # Determine active input/ASR mode
        input_mode = "local_asr"
        if backend_key in ("claude", "openclaw", "openai", "qwenpaw"):
            input_mode = str(cm.get_app_config(f"{backend_key}.input_mode", "local_asr")).strip().lower()
        asr_provider = str(cm.get_app_config("asr.model", "sense_voice")).strip().lower()
        if input_mode == "xiaoai_asr":
            asr_label = "小爱原厂识别"
        elif asr_provider == "doubao":
            asr_label = "豆包识别"
        else:
            asr_label = "本地识别"

        model_raw = ""
        session_state = "全新对话"
        degraded_reasons: list[str] = []

        if backend_key == "claude":
            claude_cfg = cm.get_app_config("claude", {}) or {}
            model_raw = str(claude_cfg.get("model", "")).strip()
            magpie_addr = str(claude_cfg.get("magpie_addr", "127.0.0.1:3426")).strip()
            magpie_bin = os.path.expanduser(str(claude_cfg.get("magpie_bin", "")).strip())
            cwd = os.path.expanduser(str(claude_cfg.get("cwd", "")).strip())

            # Probe magpie gateway reachability
            hp = _parse_host_port(magpie_addr)
            if hp:
                ok = await cls._tcp_reachable(hp[0], hp[1], timeout=0.6)
                if not ok:
                    degraded_reasons.append("模型网关暂未连通")
            if magpie_bin and not os.path.exists(magpie_bin):
                degraded_reasons.append("网关程序缺失")
            if cwd and not os.path.isdir(cwd):
                degraded_reasons.append("工作目录不存在")

            # Check persisted session continuity + live model name
            try:
                from core.claude import ClaudeManager
                status = ClaudeManager.get_status()
                if status.get("session_id"):
                    session_state = "记忆已接续"
                active_model = status.get("active_model") or status.get("model")
                if active_model:
                    model_raw = str(active_model)
            except Exception:
                pass
        elif backend_key == "openai":
            model_raw = str(cm.get_app_config("openai.model", "")).strip()

        # Check local ASR availability if in local_asr mode with Sherpa
        if input_mode == "local_asr" and asr_provider != "doubao":
            try:
                from core.services.audio.asr.sherpa import SherpaASR
                # Sherpa warms up asynchronously in background; check either recognizer loaded or model dir present
                if getattr(SherpaASR, "_recognizer", None) is None:
                    models_dir = os.path.abspath(
                        os.path.join(os.path.dirname(__file__), "..", "models")
                    )
                    if not os.path.isdir(models_dir):
                        degraded_reasons.append("本地语音模型目录缺失")
            except Exception:
                pass

        health_ok = len(degraded_reasons) == 0
        degraded_detail = "，".join(degraded_reasons)
        health_label = "各项服务正常" if health_ok else f"注意，{degraded_detail}"

        quiet_hours = cls._get_quiet_hours(startup_cfg)
        quiet_active = _is_in_quiet_hours(quiet_hours, now)

        peer_ip = peer_addr.split(":", 1)[0] if peer_addr else ""

        return {
            "name": name,
            "greeting": greeting,
            "time_spoken": time_spoken,
            "backend_key": backend_key,
            "backend": backend_label,
            "model_raw": model_raw,
            "model": _friendly_model_name(model_raw, default_label=backend_label),
            "asr": asr_label,
            "input_mode": input_mode,
            "wake_word": wake_word,
            "session_state": session_state,
            "health_ok": health_ok,
            "health": health_label,
            "degraded_reasons": degraded_reasons,
            "degraded_detail": degraded_detail,
            "peer_addr": peer_addr,
            "peer_ip": peer_ip,
            "is_reconnect": is_reconnect,
            "offline_seconds": round(offline_seconds, 1),
            "quiet_hours": list(quiet_hours),
            "quiet_hours_active": quiet_active,
        }

    @classmethod
    async def render_text(cls, ctx: dict[str, Any]) -> str:
        """Render the announcement text from callback or template."""
        configured, startup_cfg = cls._get_startup_config()
        if not configured:
            return "已连接"

        callback = startup_cfg.get("on_connected")
        if callable(callback):
            try:
                res = callback(dict(ctx))
                if inspect.isawaitable(res):
                    res = await res
                if isinstance(res, str):
                    return res.strip()
                if res is None:
                    return ""
            except Exception as exc:
                logger.error(
                    f"[Startup] Custom on_connected callback error: {exc}",
                    module=cls.LOG_MODULE,
                )

        if not ctx.get("health_ok", True):
            tpl = str(
                startup_cfg.get(
                    "degraded_template",
                    "{name}已上线，但{degraded_detail}，请检查一下。",
                )
            )
        elif ctx.get("is_reconnect"):
            tpl = str(
                startup_cfg.get(
                    "reconnect_template",
                    "{name}已重新连接，{health}。",
                )
            )
        else:
            tpl = str(
                startup_cfg.get(
                    "template",
                    "{name}已上线，{health}，{session_state}。",
                )
            )

        rendered = tpl.format_map(_SafeFormatDict(ctx)).strip()
        return rendered

    @classmethod
    def _decide_action(
        cls,
        ctx: dict[str, Any],
        *,
        force: bool = False,
    ) -> tuple[str, str]:
        """Decide action: ('speak' | 'chime' | 'silent', reason)."""
        configured, startup_cfg = cls._get_startup_config()
        if not configured:
            return ("speak", "legacy_default")

        if not startup_cfg.get("enabled", True) and not force:
            return ("silent", "disabled")

        if force:
            return ("speak", "forced")

        # Quiet hours policy
        respect_quiet = bool(startup_cfg.get("respect_quiet_hours", True))
        if respect_quiet and ctx.get("quiet_hours_active"):
            # Optionally allow speaking errors even during quiet hours
            if (not ctx.get("health_ok", True)) and bool(startup_cfg.get("speak_errors_in_quiet_hours", False)):
                return ("speak", "degraded_override_quiet")
            qmode = str(startup_cfg.get("quiet_mode", "silent")).strip().lower()
            if qmode in ("silent", "chime", "speak"):
                return (qmode, "quiet_hours")
            return ("silent", "quiet_hours")

        # Reconnect storm suppression
        if ctx.get("is_reconnect"):
            try:
                window = float(startup_cfg.get("reconnect_silent_window_seconds", 60))
            except (TypeError, ValueError):
                window = 60.0
            offline = float(ctx.get("offline_seconds", 0.0))
            if window > 0 and offline < window and ctx.get("health_ok", True):
                if startup_cfg.get("reconnect_silent_chime", False):
                    return ("chime", "brief_reconnect")
                return ("silent", "brief_reconnect")

        return ("speak", "normal")

    @classmethod
    def _load_chime_pcm(cls, path: str, volume: float) -> bytes | None:
        if not path:
            return None
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            return None
        volume = max(0.05, min(1.5, float(volume)))
        if (
            cls._pcm_cache is not None
            and cls._pcm_cache[0] == path
            and cls._pcm_cache[1] == volume
        ):
            return cls._pcm_cache[2]

        pcm: bytes | None = None
        try:
            if path.lower().endswith(".wav"):
                with wave.open(path, "rb") as wf:
                    if (
                        wf.getnchannels() == 1
                        and wf.getsampwidth() == 2
                        and wf.getframerate() == cls._PCM_SAMPLE_RATE
                    ):
                        pcm = wf.readframes(wf.getnframes())
            if pcm is None:
                pcm = subprocess.check_output(
                    [
                        "ffmpeg", "-v", "error", "-i", path,
                        "-f", "s16le", "-ac", "1", "-ar", str(cls._PCM_SAMPLE_RATE), "-",
                    ],
                    stderr=subprocess.DEVNULL,
                )
        except Exception as exc:
            logger.warning(f"Failed to load startup chime {path!r}: {exc}", module=cls.LOG_MODULE)
            return None

        if not pcm:
            return None

        if abs(volume - 1.0) > 1e-3:
            samples = array.array("h")
            samples.frombytes(pcm)
            for i, s in enumerate(samples):
                v = int(s * volume)
                samples[i] = 32767 if v > 32767 else (-32768 if v < -32768 else v)
            pcm = samples.tobytes()

        cls._pcm_cache = (path, volume, pcm)
        return pcm

    @classmethod
    async def _play_chime(cls, startup_cfg: dict[str, Any]) -> bool:
        path = str(startup_cfg.get("chime_path", "")).strip()
        if not path:
            return False
        try:
            vol = float(startup_cfg.get("chime_volume", 0.55))
        except (TypeError, ValueError):
            vol = 0.55
        pcm = cls._load_chime_pcm(path, vol)
        if not pcm:
            return False
        speaker = get_speaker()
        if not speaker:
            return False
        duration = len(pcm) / cls._PCM_BYTES_PER_SEC
        try:
            await speaker.play(buffer=pcm)
            await asyncio.sleep(duration)
            return True
        except Exception as exc:
            logger.debug(f"Startup chime playback error: {exc}", module=cls.LOG_MODULE)
            return False
        finally:
            try:
                await open_xiaoai_server.stop_playing()
            except Exception:
                pass

    @classmethod
    async def _set_speaking_led(cls, active: bool):
        speaker = get_speaker()
        if not speaker:
            return
        try:
            if active:
                await speaker.run_shell(
                    "/bin/shut_led 41 2>/dev/null; /bin/shut_led 13 2>/dev/null; "
                    "/bin/shut_led 2 2>/dev/null; /bin/shut_led 9 2>/dev/null; "
                    "/bin/show_led 3 2>/dev/null; "
                    'ubus -t 1 call mic_audio set_event \'{"event":1,"value":2}\' >/dev/null 2>&1',
                    timeout=1500,
                )
            else:
                await speaker.run_shell(
                    "/bin/shut_led 3 2>/dev/null",
                    timeout=1500,
                )
        except Exception:
            pass

    @classmethod
    def _is_conversation_active(cls) -> bool:
        try:
            from core.wakeup_session import EventManager
            for attr in ("_claude_controller", "_openclaw_controller", "_openai_controller", "_qwenpaw_controller"):
                ctrl = getattr(EventManager, attr, None)
                if ctrl and getattr(ctrl, "active", False):
                    return True
        except Exception:
            pass
        return False

    @classmethod
    async def preview(
        cls,
        *,
        peer_addr: str = "",
        is_reconnect: bool = False,
        offline_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Dry-run preview of what the startup announcement would do right now."""
        ctx = await cls.build_context(
            peer_addr=peer_addr,
            is_reconnect=is_reconnect,
            offline_seconds=offline_seconds,
        )
        text = await cls.render_text(ctx)
        action, reason = cls._decide_action(ctx, force=False)
        return {
            "text": text,
            "action": action,
            "reason": reason,
            "context": ctx,
            "last_announced_at": cls._last_announced_at,
            "last_announcement_text": cls._last_announcement_text,
            "last_action": cls._last_action,
        }

    @classmethod
    async def announce(
        cls,
        *,
        peer_addr: str = "",
        is_reconnect: bool = False,
        offline_seconds: float = 0.0,
        force: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Evaluate policy and optionally play chime + speak startup announcement."""
        async with cls._get_lock():
            configured, startup_cfg = cls._get_startup_config()
            ctx = await cls.build_context(
                peer_addr=peer_addr,
                is_reconnect=is_reconnect,
                offline_seconds=offline_seconds,
            )
            text = await cls.render_text(ctx)
            action, reason = cls._decide_action(ctx, force=force)

            if not ctx.get("health_ok", True):
                logger.warning(
                    f"⚠️ 启动健康检查发现异常: {ctx['degraded_detail']}",
                    module=cls.LOG_MODULE,
                )

            if dry_run:
                return {
                    "ok": True,
                    "dry_run": True,
                    "action": action,
                    "reason": reason,
                    "text": text,
                    "context": ctx,
                }

            if (not force) and cls._is_conversation_active():
                cls._last_action = "skipped:conversation_active"
                logger.info(
                    "跳过上线播报（当前已有活跃对话）",
                    module=cls.LOG_MODULE,
                )
                return {
                    "ok": True,
                    "action": "silent",
                    "reason": "conversation_active",
                    "text": text,
                    "context": ctx,
                }

            if action == "silent":
                cls._last_action = f"silent:{reason}"
                qh = ctx.get("quiet_hours", [23, 8])
                if reason == "quiet_hours":
                    logger.info(
                        f"🌙 静默时段 ({qh[0]:02d}:00-{qh[1]:02d}:00)，跳过上线播报（内容预览：{text}）",
                        module=cls.LOG_MODULE,
                    )
                else:
                    logger.info(
                        f"🔇 跳过上线播报 ({reason})（内容预览：{text}）",
                        module=cls.LOG_MODULE,
                    )
                return {
                    "ok": True,
                    "action": "silent",
                    "reason": reason,
                    "text": text,
                    "context": ctx,
                }

            speaker = get_speaker()
            if not speaker:
                return {
                    "ok": False,
                    "error": "Speaker not initialized",
                    "action": action,
                    "text": text,
                }

            if action == "chime":
                played = await cls._play_chime(startup_cfg)
                cls._last_action = f"chime:{reason}"
                logger.info(
                    f"🔔 上线提示音已播放 ({reason}, played={played})（静默跳过口播：{text}）",
                    module=cls.LOG_MODULE,
                )
                return {
                    "ok": True,
                    "action": "chime",
                    "reason": reason,
                    "text": text,
                    "context": ctx,
                }

            # action == "speak"
            if not text:
                cls._last_action = "silent:empty_text"
                return {
                    "ok": True,
                    "action": "silent",
                    "reason": "empty_text",
                    "text": "",
                    "context": ctx,
                }

            logger.info(
                f"🔊 上线播报 ({reason}): {text}",
                module=cls.LOG_MODULE,
            )

            led_enabled = bool(startup_cfg.get("led_enabled", True)) if configured else False
            from core.ref import get_kws
            from core.utils.base import is_audio_input_enabled

            audio_input_on = is_audio_input_enabled()
            kws = get_kws()
            if kws:
                kws.pause()
            if audio_input_on:
                try:
                    await open_xiaoai_server.stop_recording()
                except Exception:
                    pass

            try:
                try:
                    from core.claude import ClaudeManager
                    ClaudeManager.record_spoken_text(text)
                except Exception:
                    pass

                if configured and startup_cfg.get("chime_path"):
                    await cls._play_chime(startup_cfg)
                else:
                    try:
                        await open_xiaoai_server.stop_playing()
                    except Exception:
                        pass

                if led_enabled:
                    await cls._set_speaking_led(True)

                await speaker.play(text=text, blocking=True, timeout=30000)
                cls._last_announced_at = time.time()
                cls._last_announcement_text = text
                cls._last_action = f"speak:{reason}"
            except Exception as exc:
                logger.error(
                    f"上线播报失败: {exc}",
                    module=cls.LOG_MODULE,
                )
                return {
                    "ok": False,
                    "error": str(exc),
                    "action": "speak",
                    "reason": reason,
                    "text": text,
                }
            finally:
                if led_enabled:
                    await cls._set_speaking_led(False)
                await asyncio.sleep(0.30)
                if audio_input_on:
                    try:
                        await open_xiaoai_server.start_recording()
                    except Exception:
                        pass
                if kws and not cls._is_conversation_active():
                    try:
                        kws.resume(cooldown_seconds=0.40)
                    except TypeError:
                        kws.resume()

            return {
                "ok": True,
                "action": "speak",
                "reason": reason,
                "text": text,
                "context": ctx,
            }

    @classmethod
    def schedule_on_connected(
        cls,
        *,
        peer_addr: str,
        is_reconnect: bool,
        offline_seconds: float,
    ):
        """Schedule delayed announcement on the main asyncio loop after speaker connects."""
        cls.cancel_pending()
        _, startup_cfg = cls._get_startup_config()
        try:
            delay = max(0.0, float(startup_cfg.get("delay_seconds", 0.8)))
        except (TypeError, ValueError):
            delay = 0.8

        async def _runner():
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                await cls.announce(
                    peer_addr=peer_addr,
                    is_reconnect=is_reconnect,
                    offline_seconds=offline_seconds,
                    force=False,
                    dry_run=False,
                )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.error(f"Startup announce task error: {exc}", module=cls.LOG_MODULE)

        app = get_app()
        loop = app.loop if (app and app.loop and app.loop.is_running()) else None
        if loop is None:
            from core.xiaoai import XiaoAI
            loop = XiaoAI.async_loop

        if loop and loop.is_running():
            def _create():
                cls._pending_task = loop.create_task(_runner())
            loop.call_soon_threadsafe(_create)

    @classmethod
    def cancel_pending(cls):
        task = cls._pending_task
        cls._pending_task = None
        if task and not task.done():
            try:
                task.get_loop().call_soon_threadsafe(task.cancel)
            except Exception:
                pass
