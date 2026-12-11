"""Claude Code (via magpie) full-duplex native backend manager.

Runs `magpie claude run -p --input-format stream-json --output-format stream-json --verbose`
directly as a persistent subprocess per session key — no extra HTTP adapter required.

Key capabilities:
  1. Persistent `stream-json` subprocess + `--append-system-prompt` (audio-first voice rules).
  2. Automatic session_id persistence & `--resume` recovery across restarts.
  3. Non-blocking mid-turn `steer()` injection into stdin without cancelling thinking.
  4. Native background task / Subagent tracking (`task_started`, `task_progress`,
     `background_tasks_changed`, `task_notification`) and polished proactive TTS
     announcement (soft chime + LED 3 audio bar) when a background subagent finishes.
  5. Adaptive idle-time auto-compact: dynamically tracks each model's true
     `contextWindow` (e.g. 1M or 200K) and `context_tokens`; silently runs `/compact`
     only after prolonged user idle (default >= 1h) and above threshold (default 65%).
     Also listens for live `status == "compacting"` during foreground turns to speak a
     brief reassurance so the user never thinks the speaker hung.
  6. Isolated lightweight Heartbeat scheduler (default 30 min): runs in an ephemeral
     `--no-session-persistence` process so `HEARTBEAT_OK` ticks never bloat main context.
"""

import array
import asyncio
import datetime
import json
import os
import re
import subprocess
import time
import uuid
import wave
from typing import Any, Callable, Coroutine

import open_xiaoai_server

from core.utils.base import get_env
from core.utils.config import ConfigManager
from core.utils.logger import logger

_STREAM_READER_LIMIT = 10 * 1024 * 1024  # 10 MiB per NDJSON line
_SILENT_SENTINELS = frozenset({"HEARTBEAT_OK", "NOOP", "SILENT", "[SILENT]", "[NOOP]"})
_PCM_SAMPLE_RATE = 24000
_PCM_BYTES_PER_SEC = _PCM_SAMPLE_RATE * 2


def _is_silent_reply(text: str | None) -> bool:
    """Return True if Claude explicitly chose to stay silent (e.g. HEARTBEAT_OK)."""
    if not text:
        return True
    cleaned = re.sub(r"[\s`\"'。．.！!，,：:]+", "", text).upper()
    if not cleaned:
        return True
    if cleaned in _SILENT_SENTINELS:
        return True
    if cleaned.startswith("HEARTBEAT_OK") and len(cleaned) <= 20:
        return True
    return False


def _build_claude_env(magpie_addr: str, config_dir: str = "") -> dict[str, str]:
    env = os.environ.copy()
    if magpie_addr:
        env["MAGPIE_ADDR"] = magpie_addr
    if config_dir:
        os.makedirs(config_dir, exist_ok=True)
        env["CLAUDE_CONFIG_DIR"] = config_dir
    extra_path = f"{os.path.expanduser('~/.local/bin')}:/opt/homebrew/bin:/usr/local/bin"
    current_path = env.get("PATH", "")
    if extra_path not in current_path:
        env["PATH"] = f"{extra_path}:{current_path}" if current_path else extra_path
    return env


def _load_pcm_file(path: str, volume: float = 0.65) -> bytes | None:
    """Load a local WAV (or ffmpeg-decodable audio) into 24kHz mono int16 PCM."""
    if not path or not os.path.isfile(path):
        return None
    volume = max(0.05, min(1.5, float(volume)))
    pcm: bytes | None = None
    try:
        if path.lower().endswith(".wav"):
            with wave.open(path, "rb") as wf:
                if (
                    wf.getnchannels() == 1
                    and wf.getsampwidth() == 2
                    and wf.getframerate() == _PCM_SAMPLE_RATE
                ):
                    pcm = wf.readframes(wf.getnframes())
        if pcm is None:
            pcm = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-i", path,
                    "-f", "s16le", "-ac", "1", "-ar", str(_PCM_SAMPLE_RATE), "-",
                ],
                stderr=subprocess.DEVNULL,
            )
    except Exception as exc:
        logger.debug(f"[Claude] Failed to load audio {path!r}: {exc}")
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
    return pcm


def _seed_context_tokens_from_jsonl(cwd: str, session_id: str | None, config_dir: str = "") -> int:
    """Best-effort read of the latest context token count from Claude's session JSONL."""
    if not cwd or not session_id:
        return 0
    try:
        slug = re.sub(r"[^A-Za-z0-9]", "-", os.path.abspath(cwd))
        base = os.path.expanduser(config_dir) if config_dir else os.path.expanduser("~/.claude")
        path = os.path.join(base, "projects", slug, f"{session_id}.jsonl")
        if not os.path.isfile(path):
            return 0
        # Read tail (~256 KiB) for speed
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > 262144:
                f.seek(size - 262144)
                f.readline()  # align to next full line
            lines = f.read().decode("utf-8", errors="replace").splitlines()
        for raw in reversed(lines):
            if '"usage"' not in raw:
                continue
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                continue
            msg = d.get("message")
            if not isinstance(msg, dict):
                continue
            u = msg.get("usage")
            if isinstance(u, dict):
                total = (
                    int(u.get("input_tokens") or 0)
                    + int(u.get("cache_read_input_tokens") or 0)
                    + int(u.get("cache_creation_input_tokens") or 0)
                )
                if total > 0:
                    return total
    except Exception:
        pass
    return 0


class _ClaudeSessionProcess:
    """Manages one persistent `magpie claude run` stream-json subprocess."""

    def __init__(
        self,
        session_key: str,
        *,
        on_session_id: Callable[[str, str], None],
        on_unsolicited_result: Callable[[str, str | None, bool, bool], Coroutine[Any, Any, None]],
        on_compacting_started: Callable[[str], Coroutine[Any, Any, None]] | None = None,
    ):
        self.session_key = session_key
        self._on_session_id = on_session_id
        self._on_unsolicited_result = on_unsolicited_result
        self._on_compacting_started = on_compacting_started
        self._stdin_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()

        self.proc: asyncio.subprocess.Process | None = None
        self.stdout_task: asyncio.Task | None = None
        self.stderr_task: asyncio.Task | None = None
        self.session_id: str | None = None
        self.model_active: str | None = None
        self.stderr_tail: list[str] = []

        # Full-duplex turn tracking
        self.active_turn_future: asyncio.Future | None = None
        self.active_heartbeat_future: asyncio.Future | None = None
        self.active_compact_future: asyncio.Future | None = None
        self.is_busy: bool = False
        self.active_tasks: dict[str, dict[str, Any]] = {}
        self._assistant_chunks: list[str] = []
        self._pending_heartbeat: bool = False
        self._pending_compact: bool = False

        # Context & compaction telemetry
        self.context_tokens: int = 0
        self.context_window: int = 0
        self.is_compacting: bool = False
        self.last_compact_at: str | None = None
        self.last_user_activity_ts: float = 0.0
        self.reload_after_turn: bool = False

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def ensure_started(
        self,
        *,
        magpie_bin: str,
        magpie_addr: str,
        config_dir: str,
        cwd: str,
        permission_mode: str,
        model: str,
        effort: str,
        append_system_prompt: str,
        extra_args: list[str],
        resume_session_id: str | None = None,
    ):
        if self.is_running():
            return
        async with self._start_lock:
            if self.is_running():
                return
            await self._start_unlocked(
                magpie_bin=magpie_bin,
                magpie_addr=magpie_addr,
                config_dir=config_dir,
                cwd=cwd,
                permission_mode=permission_mode,
                model=model,
                effort=effort,
                append_system_prompt=append_system_prompt,
                extra_args=extra_args,
                resume_session_id=resume_session_id,
            )

    async def _start_unlocked(
        self,
        *,
        magpie_bin: str,
        magpie_addr: str,
        config_dir: str,
        cwd: str,
        permission_mode: str,
        model: str,
        effort: str,
        append_system_prompt: str,
        extra_args: list[str],
        resume_session_id: str | None = None,
    ):
        os.makedirs(cwd, exist_ok=True)
        cmd = [
            magpie_bin,
            "claude",
            "run",
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if permission_mode:
            cmd.extend(["--permission-mode", permission_mode])
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        if append_system_prompt:
            cmd.extend(["--append-system-prompt", append_system_prompt])
        if resume_session_id:
            cmd.extend(["--resume", resume_session_id])
        if extra_args:
            cmd.extend(extra_args)

        env = _build_claude_env(magpie_addr, config_dir)

        self.stderr_tail.clear()
        self.active_tasks.clear()
        self._assistant_chunks.clear()
        self.is_busy = False
        self.is_compacting = False
        self._pending_heartbeat = False
        self._pending_compact = False

        if resume_session_id and self.context_tokens == 0:
            self.context_tokens = _seed_context_tokens_from_jsonl(cwd, resume_session_id, config_dir)

        logger.info(
            f"[Claude] Starting session process key={self.session_key} "
            f"cwd={cwd} cfg_dir={config_dir or '~/.claude'} model={model or '<default>'} "
            f"effort={effort or '<default>'} perm={permission_mode} "
            f"sys_prompt={'yes' if append_system_prompt else 'no'} "
            f"resume={resume_session_id or '<new>'}"
        )
        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_READER_LIMIT,
        )
        self.stderr_task = asyncio.create_task(self._drain_stderr())
        self.stdout_task = asyncio.create_task(self._read_stdout_loop())

    async def write_user_message(self, text: str):
        """Write one user NDJSON frame to stdin (safe even while a turn is active)."""
        if not self.is_running() or not self.proc or not self.proc.stdin:
            raise RuntimeError("Claude process is not running")
        payload = {
            "type": "user",
            "message": {
                "role": "user",
                "content": text,
            },
        }
        line_bytes = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._stdin_lock:
            self.is_busy = True
            self.proc.stdin.write(line_bytes)
            await self.proc.stdin.drain()

    async def _drain_stderr(self):
        if not self.proc or not self.proc.stderr:
            return
        try:
            while True:
                raw = await self.proc.stderr.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self.stderr_tail.append(line)
                    if len(self.stderr_tail) > 40:
                        self.stderr_tail.pop(0)
                    logger.debug(f"[Claude stderr:{self.session_key}] {line}")
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug(f"[Claude stderr:{self.session_key}] drain error: {exc}")

    async def _read_stdout_loop(self):
        """Continuous reader handling foreground turns, compact events, subagent wakeups, and heartbeats."""
        proc = self.proc
        if not proc or not proc.stdout:
            return
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    rc = proc.returncode
                    tail = " | ".join(self.stderr_tail[-5:])
                    logger.warning(
                        f"[Claude] Process EOF key={self.session_key} rc={rc} stderr={tail!r}"
                    )
                    self.is_busy = False
                    self.is_compacting = False
                    self.active_tasks.clear()
                    self._fail_pending_futures(
                        RuntimeError(f"Claude process exited (rc={rc}): {tail}")
                    )
                    break

                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("{"):
                    if line:
                        logger.debug(f"[Claude stdout:{self.session_key}] {line}")
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug(f"[Claude] Non-JSON line: {line[:200]}")
                    continue

                self._handle_event(event)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(f"[Claude] stdout reader error: {type(exc).__name__}: {exc}")
            self.is_busy = False
            self.is_compacting = False
            self._fail_pending_futures(exc)

    def _fail_pending_futures(self, exc: Exception):
        for fut in (self.active_turn_future, self.active_heartbeat_future, self.active_compact_future):
            if fut and not fut.done():
                fut.set_exception(exc)

    def _update_context_window_from_model_usage(self, model_usage: Any):
        if not isinstance(model_usage, dict):
            return
        chosen = None
        if self.model_active and isinstance(model_usage.get(self.model_active), dict):
            chosen = model_usage[self.model_active]
        else:
            for val in model_usage.values():
                if isinstance(val, dict) and val.get("contextWindow"):
                    chosen = val
                    break
        if chosen:
            cw = int(chosen.get("contextWindow") or 0)
            if cw > 0:
                self.context_window = cw

    def _handle_event(self, event: dict[str, Any]):
        ev_type = event.get("type")
        ev_session_id = event.get("session_id")
        if isinstance(ev_session_id, str) and ev_session_id:
            if self.session_id != ev_session_id:
                self.session_id = ev_session_id
                self._on_session_id(self.session_key, ev_session_id)

        if ev_type == "system":
            subtype = event.get("subtype")
            if subtype == "init":
                self.model_active = event.get("model") or self.model_active
                logger.info(
                    f"[Claude] Ready session_id={self.session_id} "
                    f"model={self.model_active} perm={event.get('permissionMode')}"
                )
            elif subtype == "status":
                status_val = event.get("status")
                if status_val == "compacting":
                    was_compacting = self.is_compacting
                    self.is_compacting = True
                    logger.info(
                        f"[Claude] 🗜️ Context compacting started "
                        f"(tokens={self.context_tokens}, window={self.context_window or 'unknown'})"
                    )
                    if (
                        not was_compacting
                        and not self._pending_compact
                        and self._on_compacting_started
                        and self.active_turn_future
                        and not self.active_turn_future.done()
                    ):
                        asyncio.create_task(self._on_compacting_started(self.session_key))
                elif status_val is None and self.is_compacting:
                    self.is_compacting = False
            elif subtype == "compact_boundary":
                self.is_compacting = False
                self.last_compact_at = datetime.datetime.now().isoformat(timespec="seconds")
                meta = event.get("compact_metadata") or {}
                pre_tokens = meta.get("pre_tokens")
                trigger = meta.get("trigger")
                # Reset token estimate until the next assistant usage reports exact post-compact size
                if isinstance(pre_tokens, (int, float)) and pre_tokens > 0:
                    self.context_tokens = min(self.context_tokens, int(pre_tokens * 0.25))
                logger.info(
                    f"[Claude] ✅ Context compact complete (trigger={trigger}, pre_tokens={pre_tokens})"
                )
            elif subtype == "background_tasks_changed":
                tasks = event.get("tasks") or []
                new_map: dict[str, dict[str, Any]] = {}
                for t in tasks:
                    if isinstance(t, dict) and t.get("task_id"):
                        new_map[str(t["task_id"])] = {
                            "task_id": str(t["task_id"]),
                            "task_type": t.get("task_type", ""),
                            "description": t.get("description", ""),
                            "status": t.get("status", "running"),
                        }
                self.active_tasks = new_map
                logger.info(
                    f"[Claude] Background tasks count={len(self.active_tasks)}: "
                    f"{[t.get('description') or t.get('task_id') for t in self.active_tasks.values()]}"
                )
            elif subtype == "task_started":
                tid = str(event.get("task_id") or "")
                desc = event.get("description") or ""
                if tid:
                    self.active_tasks[tid] = {
                        "task_id": tid,
                        "task_type": event.get("task_type", ""),
                        "description": desc,
                        "status": "running",
                    }
                logger.info(f"[Claude] 🚀 Subagent/task started ({tid}): {desc}")
            elif subtype == "task_progress":
                tid = str(event.get("task_id") or "")
                desc = event.get("description") or ""
                if tid and tid in self.active_tasks and desc:
                    self.active_tasks[tid]["last_progress"] = desc
                logger.debug(f"[Claude] Task progress ({tid}): {desc}")
            elif subtype == "task_notification":
                tid = str(event.get("task_id") or "")
                status = event.get("status") or "completed"
                summary = event.get("summary") or ""
                self.active_tasks.pop(tid, None)
                self.is_busy = True
                logger.info(f"[Claude] 📬 Task notification ({tid}) status={status}: {summary[:120]}")
            elif subtype == "api_retry":
                logger.warning(
                    f"[Claude] API retry attempt={event.get('attempt')} "
                    f"status={event.get('error_status')} error={event.get('error')}"
                )

        elif ev_type == "assistant":
            # Only accumulate parent assistant text & context usage, ignoring subagent turns
            if event.get("parent_tool_use_id") is not None:
                return
            msg = event.get("message")
            if isinstance(msg, dict):
                usage = msg.get("usage")
                if isinstance(usage, dict):
                    ctx = (
                        int(usage.get("input_tokens") or 0)
                        + int(usage.get("cache_read_input_tokens") or 0)
                        + int(usage.get("cache_creation_input_tokens") or 0)
                    )
                    if ctx > 0:
                        self.context_tokens = ctx
                content = msg.get("content")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            txt = block.get("text", "")
                            if txt:
                                self._assistant_chunks.append(txt)

        elif ev_type == "result":
            self.is_busy = False
            self.is_compacting = False
            self._update_context_window_from_model_usage(event.get("modelUsage"))

            is_error = bool(event.get("is_error"))
            result_text = event.get("result")
            if isinstance(result_text, str) and result_text.strip():
                final_text = result_text.strip()
            else:
                final_text = "".join(self._assistant_chunks).strip() or None
            self._assistant_chunks.clear()

            # 1. Foreground interactive voice turn waiting?
            if self.active_turn_future and not self.active_turn_future.done():
                fut = self.active_turn_future
                self.active_turn_future = None
                fut.set_result((final_text, self.session_id, is_error))
                if self.reload_after_turn and not self.active_tasks:
                    self.reload_after_turn = False
                    logger.info(f"[Claude] 🔄 Applying deferred hot-reload for key={self.session_key}")
                    asyncio.create_task(self.stop())
                return

            # 2. Silent idle auto-compact waiting?
            if self.active_compact_future and not self.active_compact_future.done():
                fut = self.active_compact_future
                self.active_compact_future = None
                self._pending_compact = False
                fut.set_result((final_text, self.session_id, is_error))
                return

            # 3. Legacy inline heartbeat turn waiting?
            if self.active_heartbeat_future and not self.active_heartbeat_future.done():
                fut = self.active_heartbeat_future
                self.active_heartbeat_future = None
                self._pending_heartbeat = False
                fut.set_result((final_text, self.session_id, is_error))
                return

            # 4. Unsolicited async wakeup (e.g., background subagent finished after user turn ended)
            was_hb = self._pending_heartbeat
            self._pending_heartbeat = False
            if self._pending_compact:
                self._pending_compact = False
                return
            asyncio.create_task(
                self._on_unsolicited_result(self.session_key, final_text, is_error, was_hb)
            )

    async def stop(self):
        proc = self.proc
        self.proc = None
        self.is_busy = False
        self.is_compacting = False
        self.active_tasks.clear()
        for task in (self.stdout_task, self.stderr_task):
            if task and not task.done():
                task.cancel()
        self.stdout_task = None
        self.stderr_task = None
        if proc and proc.returncode is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass


class ClaudeManager:
    """Manager for native Claude Code subprocess sessions, Steer, Auto-Compact, and Heartbeat."""

    _initialized = False
    _enabled = False
    _magpie_bin = os.path.expanduser("~/.local/bin/magpie")
    _magpie_addr = "127.0.0.1:3426"
    _cwd = os.path.expanduser("~/services/ai-butler")
    _config_dir = ""
    _persona_path = ""
    _sessions_path = os.path.expanduser("~/services/ai-butler/sessions.json")
    _permission_mode = "bypassPermissions"
    _model = ""
    _effort = ""
    _append_system_prompt = ""
    _extra_args: list[str] = []
    _session_key = "agent:butler:open-xiaoai-bridge"
    _response_timeout = 300
    _reset_keywords: list[str] = ["开启新对话", "新开对话", "重置对话"]

    # Heartbeat config
    _heartbeat_enabled = True
    _heartbeat_interval = 1800
    _heartbeat_quiet_hours = (23, 8)
    _heartbeat_isolated = True
    _heartbeat_model = ""
    _heartbeat_task: asyncio.Task | None = None
    _last_heartbeat_at: str | None = None
    _last_heartbeat_result: str | None = None
    _last_heartbeat_silent: bool | None = None

    # Adaptive idle auto-compact config
    _auto_compact_enabled = True
    _auto_compact_idle_seconds = 3600
    _auto_compact_threshold_ratio = 0.65
    _auto_compact_max_tokens = 0
    _auto_compact_check_interval = 300
    _auto_compact_instructions = (
        "保留近期话题、用户偏好和未完成事项，重要事实已记录在 memory/ 目录中。"
    )
    _auto_compact_task: asyncio.Task | None = None
    _seeded_context_tokens: int = 0

    # Proactive announcement audio chime
    _announce_sound_path = ""
    _announce_sound_volume = 0.65
    _announce_pcm_cache: tuple[str, float, bytes] | None = None

    _tts_provider: str | None = None
    _tts_speaker = "xiaoai"
    _tts_speed = 1.0
    _session_tts_speakers: dict[str, str] = {}
    _rule_prompt = ""
    _rule_prompt_for_skill = ""

    _processes: dict[str, _ClaudeSessionProcess] = {}
    _persisted_sessions: dict[str, str] = {}
    _response_events: dict[str, asyncio.Future] = {}
    _response_texts: dict[str, str] = {}
    _response_tts_speakers: dict[str, str] = {}
    _tts_lock: asyncio.Lock | None = None
    _recent_tts_entries: list[tuple[float, str]] = []
    last_error: str | None = None

    @classmethod
    def _normalize_echo_text(cls, text: str) -> str:
        import re as _re
        return _re.sub(r"[\s\W_]+", "", (text or "").lower())

    @classmethod
    def record_spoken_text(cls, text: str) -> None:
        """Record recently spoken TTS text so local ASR can discard speaker self-echo."""
        norm = cls._normalize_echo_text(text)
        if not norm:
            return
        now = time.monotonic()
        cls._recent_tts_entries.append((now, norm))
        # Prune entries older than 60s
        cutoff = now - 60.0
        cls._recent_tts_entries = [
            (ts, txt) for ts, txt in cls._recent_tts_entries if ts >= cutoff
        ][-20:]

    @classmethod
    def is_likely_tts_echo(cls, asr_text: str) -> bool:
        """Return True if ASR text closely matches recent speaker TTS output."""
        cfg = ConfigManager.instance().get_app_config("claude.echo_guard", {}) or {}
        if cfg is False or (isinstance(cfg, dict) and not cfg.get("enabled", True)):
            return False
        window_s = float(cfg.get("window_seconds", 18.0)) if isinstance(cfg, dict) else 18.0
        overlap_threshold = float(cfg.get("overlap_threshold", 0.60)) if isinstance(cfg, dict) else 0.60
        min_chars = int(cfg.get("min_chars", 4)) if isinstance(cfg, dict) else 4

        norm_asr = cls._normalize_echo_text(asr_text)
        if not norm_asr:
            return False

        now = time.monotonic()
        cutoff = now - max(1.0, window_s)
        recent = [txt for ts, txt in cls._recent_tts_entries if ts >= cutoff]
        if not recent:
            return False

        for norm_tts in reversed(recent):
            if norm_asr == norm_tts:
                return True
            if len(norm_asr) < min_chars:
                continue
            if norm_asr in norm_tts:
                return True
            # Bigram containment: fraction of ASR bigrams that appear in recent TTS
            if len(norm_asr) >= 4 and len(norm_tts) >= 4:
                asr_bg = [norm_asr[i : i + 2] for i in range(len(norm_asr) - 1)]
                tts_bg_set = {norm_tts[i : i + 2] for i in range(len(norm_tts) - 1)}
                hits = sum(1 for bg in asr_bg if bg in tts_bg_set)
                ratio = hits / len(asr_bg)
                if ratio >= overlap_threshold:
                    return True
        return False

    @classmethod
    def _get_tts_lock(cls) -> asyncio.Lock:
        if cls._tts_lock is None:
            cls._tts_lock = asyncio.Lock()
        return cls._tts_lock

    @classmethod
    def _get_announce_pcm(cls) -> bytes | None:
        if not cls._announce_sound_path:
            return None
        if (
            cls._announce_pcm_cache is not None
            and cls._announce_pcm_cache[0] == cls._announce_sound_path
            and cls._announce_pcm_cache[1] == cls._announce_sound_volume
        ):
            return cls._announce_pcm_cache[2]
        pcm = _load_pcm_file(cls._announce_sound_path, cls._announce_sound_volume)
        if pcm:
            cls._announce_pcm_cache = (cls._announce_sound_path, cls._announce_sound_volume, pcm)
        return pcm

    @classmethod
    def initialize_from_config(cls):
        """Initialize ClaudeManager from APP_CONFIG['claude'] and environment variables."""
        if cls._initialized:
            return
        cls._initialized = True
        logger.info("[Claude] Initializing from config...")

        config = ConfigManager.instance().get_app_config("claude", {}) or {}
        if not isinstance(config, dict):
            config = {}

        env_enabled = get_env("CLAUDE_ENABLE", "").lower()
        if env_enabled in ("1", "true", "yes"):
            cls._enabled = True
        elif env_enabled in ("0", "false", "no"):
            cls._enabled = False
        else:
            cls._enabled = bool(config.get("enabled", False))

        cls._magpie_bin = os.path.expanduser(
            str(config.get("magpie_bin", "~/.local/bin/magpie") or "~/.local/bin/magpie")
        )
        cls._magpie_addr = str(config.get("magpie_addr", "127.0.0.1:3426") or "").strip()
        cls._cwd = os.path.expanduser(
            str(config.get("cwd", "~/services/ai-butler") or "~/services/ai-butler")
        )
        raw_cfg_dir = str(config.get("config_dir", "") or "").strip()
        cls._config_dir = os.path.expanduser(raw_cfg_dir) if raw_cfg_dir else ""
        raw_persona = str(config.get("persona_path", "") or "").strip()
        cls._persona_path = os.path.expanduser(raw_persona) if raw_persona else ""
        cls._sessions_path = os.path.expanduser(
            str(
                config.get("sessions_path", "~/services/ai-butler/sessions.json")
                or "~/services/ai-butler/sessions.json"
            )
        )
        cls._permission_mode = str(config.get("permission_mode", "bypassPermissions") or "bypassPermissions")
        cls._model = str(config.get("model", "") or "").strip()
        cls._effort = str(config.get("effort", "") or "").strip()

        sys_prompt = str(config.get("append_system_prompt", "") or "").strip()
        sys_prompt_file = os.path.expanduser(str(config.get("append_system_prompt_file", "") or "").strip())
        if not sys_prompt and sys_prompt_file and os.path.isfile(sys_prompt_file):
            try:
                with open(sys_prompt_file, "r", encoding="utf-8") as f:
                    sys_prompt = f.read().strip()
            except Exception as exc:
                logger.warning(f"[Claude] Failed to read append_system_prompt_file: {exc}")
        cls._append_system_prompt = sys_prompt

        raw_extra = config.get("extra_args", [])
        cls._extra_args = [str(x) for x in raw_extra] if isinstance(raw_extra, list) else []
        cls._session_key = str(
            config.get("session_key", "agent:butler:open-xiaoai-bridge")
            or "agent:butler:open-xiaoai-bridge"
        )
        cls._response_timeout = int(config.get("response_timeout", 300))

        raw_reset = config.get("reset_keywords", ["开启新对话", "新开对话", "重置对话"])
        cls._reset_keywords = (
            [str(k).strip() for k in raw_reset if str(k).strip()]
            if isinstance(raw_reset, list)
            else ["开启新对话", "新开对话", "重置对话"]
        )

        hb = config.get("heartbeat", {}) or {}
        if not isinstance(hb, dict):
            hb = {}
        cls._heartbeat_enabled = bool(hb.get("enabled", True))
        cls._heartbeat_interval = max(60, int(hb.get("interval_seconds", 1800)))
        cls._heartbeat_isolated = bool(hb.get("isolated", True))
        cls._heartbeat_model = str(hb.get("model", "") or "").strip()
        qh = hb.get("quiet_hours", [23, 8])
        if isinstance(qh, (list, tuple)) and len(qh) == 2:
            cls._heartbeat_quiet_hours = (int(qh[0]), int(qh[1]))
        else:
            cls._heartbeat_quiet_hours = (23, 8)

        ac = config.get("auto_compact", {}) or {}
        if not isinstance(ac, dict):
            ac = {}
        cls._auto_compact_enabled = bool(ac.get("enabled", True))
        cls._auto_compact_idle_seconds = max(300, int(ac.get("idle_seconds", 3600)))
        try:
            cls._auto_compact_threshold_ratio = max(0.2, min(0.9, float(ac.get("threshold_ratio", 0.65))))
        except (TypeError, ValueError):
            cls._auto_compact_threshold_ratio = 0.65
        cls._auto_compact_max_tokens = max(0, int(ac.get("max_tokens", 0) or 0))
        cls._auto_compact_check_interval = max(60, int(ac.get("check_interval_seconds", 300)))
        cls._auto_compact_instructions = str(
            ac.get(
                "instructions",
                "保留近期话题、用户偏好和未完成事项，重要事实已记录在 memory/ 目录中。",
            )
            or ""
        ).strip()

        cls._announce_sound_path = os.path.expanduser(
            str(config.get("announce_sound_path", "") or "").strip()
        )
        try:
            cls._announce_sound_volume = float(config.get("announce_sound_volume", 0.65))
        except (TypeError, ValueError):
            cls._announce_sound_volume = 0.65

        configured_provider = config.get("tts_provider")
        cls._tts_provider = (
            str(configured_provider).strip().lower()
            if configured_provider
            else None
        )
        cls._tts_speaker = config.get("tts_speaker", "xiaoai")
        raw_speakers = config.get("session_tts_speakers", {})
        cls._session_tts_speakers = (
            {str(k): str(v) for k, v in raw_speakers.items() if k and v}
            if isinstance(raw_speakers, dict)
            else {}
        )
        cls._tts_speed = float(config.get("tts_speed", 1.0))
        cls._rule_prompt = str(config.get("rule_prompt", "") or "")
        cls._rule_prompt_for_skill = str(config.get("rule_prompt_for_skill", "") or "")

        cls._load_persisted_sessions()
        persisted_sid = cls._persisted_sessions.get(cls._session_key)
        cls._seeded_context_tokens = _seed_context_tokens_from_jsonl(cls._cwd, persisted_sid, cls._config_dir)

        if cls._enabled:
            logger.info(
                f"[Claude] Enabled, cwd={cls._cwd}, model={cls._model or '<default>'}, "
                f"effort={cls._effort or '<default>'}, perm={cls._permission_mode}, "
                f"sys_prompt={'yes' if cls._append_system_prompt else 'no'}, "
                f"heartbeat={cls._heartbeat_enabled}({cls._heartbeat_interval}s, isolated={cls._heartbeat_isolated}), "
                f"auto_compact={cls._auto_compact_enabled}(idle>={cls._auto_compact_idle_seconds}s, "
                f"ratio={cls._auto_compact_threshold_ratio:.0%}, cap={cls._auto_compact_max_tokens or 'none'})"
            )

    @classmethod
    def _load_persisted_sessions(cls):
        try:
            if os.path.isfile(cls._sessions_path):
                with open(cls._sessions_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    cls._persisted_sessions = {
                        str(k): str(v) for k, v in data.items() if k and v
                    }
        except Exception as exc:
            logger.warning(f"[Claude] Failed to load persisted sessions: {exc}")

    @classmethod
    def _save_persisted_sessions(cls):
        try:
            os.makedirs(os.path.dirname(cls._sessions_path), exist_ok=True)
            tmp_path = cls._sessions_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(cls._persisted_sessions, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp_path, cls._sessions_path)
        except Exception as exc:
            logger.warning(f"[Claude] Failed to save persisted sessions: {exc}")

    @classmethod
    def _on_session_id(cls, session_key: str, sid: str):
        if cls._persisted_sessions.get(session_key) != sid:
            cls._persisted_sessions[session_key] = sid
            cls._save_persisted_sessions()

    @classmethod
    async def connect(cls) -> bool:
        if not cls._initialized:
            cls.initialize_from_config()
        if cls._enabled and cls._heartbeat_enabled:
            cls._start_heartbeat_scheduler()
        if cls._enabled and cls._auto_compact_enabled:
            cls._start_auto_compact_scheduler()
        return cls._enabled

    # ------------------------------------------------------------------
    # Heartbeat (isolated ephemeral process by default — zero main-session bloat)
    # ------------------------------------------------------------------

    @classmethod
    def _start_heartbeat_scheduler(cls):
        if cls._heartbeat_task and not cls._heartbeat_task.done():
            return
        cls._heartbeat_task = asyncio.create_task(cls._heartbeat_loop())
        logger.info(
            f"[Claude] 💓 Heartbeat scheduler started (every {cls._heartbeat_interval}s, "
            f"isolated={cls._heartbeat_isolated}, "
            f"quiet_hours={cls._heartbeat_quiet_hours[0]:02d}:00-{cls._heartbeat_quiet_hours[1]:02d}:00)"
        )

    @classmethod
    async def _heartbeat_loop(cls):
        try:
            while cls._enabled and cls._heartbeat_enabled:
                await asyncio.sleep(cls._heartbeat_interval)
                if not cls._enabled or not cls._heartbeat_enabled:
                    break
                try:
                    await cls.trigger_heartbeat(reason="scheduled")
                except Exception as exc:
                    logger.warning(f"[Claude] Scheduled heartbeat error: {exc}")
        except asyncio.CancelledError:
            logger.debug("[Claude] Heartbeat scheduler stopped")

    @classmethod
    def _is_in_quiet_hours(cls, now: datetime.datetime) -> bool:
        start_h, end_h = cls._heartbeat_quiet_hours
        h = now.hour
        if start_h == end_h:
            return False
        if start_h < end_h:
            return start_h <= h < end_h
        return h >= start_h or h < end_h

    @classmethod
    async def _run_isolated_heartbeat_prompt(cls, prompt: str) -> tuple[str | None, bool]:
        """Run a one-shot ephemeral Claude process (--no-session-persistence) for heartbeat."""
        os.makedirs(cls._cwd, exist_ok=True)
        cmd = [
            cls._magpie_bin,
            "claude",
            "run",
            "-p",
            "--no-session-persistence",
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            "4",
        ]
        if cls._permission_mode:
            cmd.extend(["--permission-mode", cls._permission_mode])
        hb_model = cls._heartbeat_model or cls._model
        if hb_model:
            cmd.extend(["--model", hb_model])
        if cls._effort:
            cmd.extend(["--effort", cls._effort])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cls._cwd,
            env=_build_claude_env(cls._magpie_addr, cls._config_dir),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_READER_LIMIT,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")),
                timeout=90,
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            raise TimeoutError("Isolated heartbeat process timed out after 90s")

        assistant_chunks: list[str] = []
        final_text: str | None = None
        is_error = False
        for raw in stdout_bytes.decode("utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ev.get("type")
            if t == "assistant" and ev.get("parent_tool_use_id") is None:
                msg = ev.get("message")
                if isinstance(msg, dict):
                    for block in msg.get("content") or []:
                        if isinstance(block, dict) and block.get("type") == "text":
                            txt = block.get("text", "")
                            if txt:
                                assistant_chunks.append(txt)
            elif t == "result":
                is_error = bool(ev.get("is_error"))
                res = ev.get("result")
                if isinstance(res, str) and res.strip():
                    final_text = res.strip()
                else:
                    final_text = "".join(assistant_chunks).strip() or None

        if final_text is None and proc.returncode not in (0, None):
            err_tail = stderr_bytes.decode("utf-8", errors="replace").strip()[-300:]
            raise RuntimeError(f"Isolated heartbeat rc={proc.returncode}: {err_tail}")
        return final_text, is_error

    @classmethod
    async def trigger_heartbeat(
        cls,
        *,
        reason: str = "manual",
        extra_context: str = "",
        speak: bool = True,
    ) -> dict[str, Any]:
        """Run a heartbeat check.

        When `heartbeat.isolated` is True (default), runs in an ephemeral
        `--no-session-persistence` subprocess so main conversation context is
        never bloated by periodic `HEARTBEAT_OK` turns.
        """
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            return {"ok": False, "error": "Claude backend disabled"}

        session_key = cls._session_key
        main_proc = cls._processes.get(session_key)

        if main_proc and main_proc.active_turn_future and not main_proc.active_turn_future.done():
            logger.info("[Claude] 💓 Heartbeat skipped (foreground turn active)")
            return {"ok": True, "skipped": True, "reason": "foreground_turn_active"}

        now = datetime.datetime.now()
        quiet = cls._is_in_quiet_hours(now)
        weekday_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        time_str = f"{now.strftime('%Y-%m-%d %H:%M')}（{weekday_names[now.weekday()]}）"
        active_tasks = main_proc.active_tasks if main_proc else {}
        tasks_summary = (
            "无"
            if not active_tasks
            else "；".join(
                f"{t.get('description') or tid}({t.get('status')})"
                for tid, t in active_tasks.items()
            )
        )
        quiet_hint = (
            f"当前处于夜间静默时段（{cls._heartbeat_quiet_hours[0]:02d}:00-{cls._heartbeat_quiet_hours[1]:02d}:00），"
            f"除非有明确紧急事项，否则不要出声打扰，直接回复 HEARTBEAT_OK。"
            if quiet
            else "当前为正常活动时段，如有到期提醒或重要事项可直接语音提醒。"
        )
        prompt = (
            f"[HEARTBEAT | trigger={reason}]\n"
            f"当前本地时间：{time_str}\n"
            f"静默时段状态：{quiet_hint}\n"
            f"当前后台任务：{tasks_summary}\n"
            + (f"附加信息：{extra_context}\n" if extra_context else "")
            + "请快速检查你的记忆目录 memory/（特别是 reminders.md、todos.md）以及任务状态：\n"
            "- 如果现在没有需要通过音箱语音提醒主人的重要事情，请**只回复唯一一行**：HEARTBEAT_OK（不要加其他字）。\n"
            "- 如果确实有重要到期提醒或异常需要立即告知，请先在 memory/ 中标记已提醒避免重复，然后用 1 到 2 句自然简短的中文口语直接输出要播报的内容（不要 Markdown）。"
        )

        logger.info(
            f"[Claude] 💓 Triggering heartbeat (reason={reason}, quiet={quiet}, isolated={cls._heartbeat_isolated})"
        )
        try:
            if cls._heartbeat_isolated:
                reply, is_error = await cls._run_isolated_heartbeat_prompt(prompt)
            else:
                session_proc = cls._get_or_create_process(session_key)
                if session_proc.active_heartbeat_future and not session_proc.active_heartbeat_future.done():
                    return {"ok": True, "skipped": True, "reason": "heartbeat_already_running"}
                await cls._ensure_process(session_proc)
                loop = asyncio.get_running_loop()
                hb_future = loop.create_future()
                session_proc.active_heartbeat_future = hb_future
                session_proc._pending_heartbeat = True
                await session_proc.write_user_message(prompt)
                reply, _sid, is_error = await asyncio.wait_for(hb_future, timeout=90)

            silent = is_error or _is_silent_reply(reply)
            cls._last_heartbeat_at = now.isoformat(timespec="seconds")
            cls._last_heartbeat_silent = silent
            cls._last_heartbeat_result = "HEARTBEAT_OK" if silent else (reply or "")

            if silent:
                logger.info(f"[Claude] 💓 Heartbeat OK (silent, reason={reason})")
            else:
                logger.info(f"[Claude] 💓 Heartbeat alert -> speaking: {reply}")
                if speak and reply:
                    await cls._announce_proactively(reply, session_key=session_key)

            return {
                "ok": True,
                "isolated": cls._heartbeat_isolated,
                "silent": silent,
                "reply": reply,
                "quiet_hours": quiet,
                "timestamp": cls._last_heartbeat_at,
            }
        except Exception as exc:
            if main_proc and not cls._heartbeat_isolated:
                main_proc.active_heartbeat_future = None
                main_proc._pending_heartbeat = False
            logger.warning(f"[Claude] Heartbeat failed: {type(exc).__name__}: {exc}")
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------
    # Adaptive idle auto-compact (tracks live model contextWindow: 1M / 200K / ...)
    # ------------------------------------------------------------------

    @classmethod
    def _compute_compact_threshold(cls, context_window: int) -> int:
        window = context_window if context_window > 0 else 200_000
        ratio_limit = int(window * cls._auto_compact_threshold_ratio)
        if cls._auto_compact_max_tokens > 0:
            return min(ratio_limit, cls._auto_compact_max_tokens)
        return ratio_limit

    @classmethod
    def _start_auto_compact_scheduler(cls):
        if cls._auto_compact_task and not cls._auto_compact_task.done():
            return
        cls._auto_compact_task = asyncio.create_task(cls._auto_compact_loop())
        logger.info(
            f"[Claude] 🗜️ Idle auto-compact scheduler started "
            f"(check every {cls._auto_compact_check_interval}s, "
            f"idle>={cls._auto_compact_idle_seconds}s, ratio={cls._auto_compact_threshold_ratio:.0%})"
        )

    @classmethod
    async def _auto_compact_loop(cls):
        try:
            while cls._enabled and cls._auto_compact_enabled:
                await asyncio.sleep(cls._auto_compact_check_interval)
                if not cls._enabled or not cls._auto_compact_enabled:
                    break
                try:
                    await cls.trigger_compact(reason="idle_auto", force=False)
                except Exception as exc:
                    logger.warning(f"[Claude] Idle auto-compact check error: {exc}")
        except asyncio.CancelledError:
            logger.debug("[Claude] Auto-compact scheduler stopped")

    @classmethod
    async def trigger_compact(
        cls,
        *,
        reason: str = "manual",
        force: bool = False,
        instructions: str = "",
    ) -> dict[str, Any]:
        """Silently compact the main Claude session when idle and over threshold (or forced)."""
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            return {"ok": False, "error": "Claude backend disabled"}

        session_key = cls._session_key
        proc = cls._processes.get(session_key)
        if not proc or not proc.is_running():
            if not force:
                return {"ok": True, "skipped": True, "reason": "process_not_running"}
            proc = cls._get_or_create_process(session_key)
            await cls._ensure_process(proc)

        if proc.is_busy or proc.is_compacting or proc.active_tasks:
            return {"ok": True, "skipped": True, "reason": "session_busy"}
        if proc.active_turn_future and not proc.active_turn_future.done():
            return {"ok": True, "skipped": True, "reason": "foreground_turn_active"}
        if proc.active_compact_future and not proc.active_compact_future.done():
            return {"ok": True, "skipped": True, "reason": "compact_already_running"}

        now_ts = time.time()
        idle_sec = int(now_ts - proc.last_user_activity_ts) if proc.last_user_activity_ts > 0 else 0
        threshold = cls._compute_compact_threshold(proc.context_window)

        if not force:
            if proc.last_user_activity_ts <= 0 or idle_sec < cls._auto_compact_idle_seconds:
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "not_idle_enough",
                    "idle_seconds": idle_sec,
                    "required_idle_seconds": cls._auto_compact_idle_seconds,
                }
            if proc.context_tokens < threshold:
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "below_threshold",
                    "context_tokens": proc.context_tokens,
                    "threshold": threshold,
                }

        focus = (instructions or cls._auto_compact_instructions).strip()
        cmd_text = f"/compact {focus}" if focus else "/compact"
        pre_tokens = proc.context_tokens
        logger.info(
            f"[Claude] 🗜️ Triggering silent compact (reason={reason}, force={force}, "
            f"tokens={pre_tokens}, window={proc.context_window or 'unknown'}, idle={idle_sec}s)"
        )
        loop = asyncio.get_running_loop()
        compact_future = loop.create_future()
        proc.active_compact_future = compact_future
        proc._pending_compact = True
        try:
            await proc.write_user_message(cmd_text)
            reply, _sid, is_error = await asyncio.wait_for(compact_future, timeout=180)
            proc.last_compact_at = datetime.datetime.now().isoformat(timespec="seconds")
            logger.info(
                f"[Claude] 🗜️ Silent compact finished (error={is_error}, "
                f"pre_tokens={pre_tokens}, post_tokens={proc.context_tokens})"
            )
            return {
                "ok": not is_error,
                "reason": reason,
                "pre_tokens": pre_tokens,
                "post_tokens": proc.context_tokens,
                "context_window": proc.context_window,
                "reply": reply,
                "timestamp": proc.last_compact_at,
            }
        except Exception as exc:
            proc.active_compact_future = None
            proc._pending_compact = False
            logger.warning(f"[Claude] Silent compact failed: {type(exc).__name__}: {exc}")
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    @classmethod
    async def _handle_compacting_started(cls, session_key: str):
        """Reassure the user concisely if auto-compact triggers mid-foreground voice turn."""
        from core.ref import get_kws, get_speaker

        from core.utils.base import is_audio_input_enabled

        speaker = get_speaker()
        if not speaker:
            return
        kws = get_kws()
        reassurance = "记忆有点满，我先整理一下，马上回你"
        logger.info("[Claude] 🗣️ Mid-turn auto-compact detected -> speaking brief reassurance")
        async with cls._get_tts_lock():
            was_kws_paused = bool(getattr(kws, "paused", True)) if kws else True
            if kws:
                kws.pause()
            if is_audio_input_enabled():
                try:
                    await open_xiaoai_server.stop_recording()
                except Exception:
                    pass
            try:
                await open_xiaoai_server.stop_playing()
            except Exception:
                pass
            try:
                cls.record_spoken_text(reassurance)
                await speaker.run_shell(
                    "/bin/shut_led 2 2>/dev/null; /bin/show_led 3 2>/dev/null; "
                    'ubus -t 1 call mic_audio set_event \'{"event":1,"value":2}\' >/dev/null 2>&1',
                    timeout=2000,
                )
                await cls._play_response_with_tts(
                    reassurance,
                    tts_speaker=cls.get_tts_speaker_for_session_key(session_key),
                )
            except Exception as exc:
                logger.debug(f"[Claude] Mid-turn compact reassurance error: {exc}")
            finally:
                proc = cls._processes.get(session_key)
                if proc and proc.is_busy:
                    try:
                        await speaker.run_shell(
                            "/bin/shut_led 3 2>/dev/null; /bin/show_led 2 2>/dev/null",
                            timeout=2000,
                        )
                    except Exception:
                        pass
                await asyncio.sleep(0.28)
                if is_audio_input_enabled():
                    try:
                        await open_xiaoai_server.start_recording()
                    except Exception:
                        pass
                if kws and not was_kws_paused:
                    try:
                        kws.resume(cooldown_seconds=0.35)
                    except TypeError:
                        kws.resume()

    # ------------------------------------------------------------------
    # Async background task completion & proactive speaker announcements
    # ------------------------------------------------------------------

    @classmethod
    async def _handle_unsolicited_result(
        cls,
        session_key: str,
        text: str | None,
        is_error: bool,
        was_heartbeat: bool,
    ):
        """Handle async replies (e.g., background subagent completed after turn returned)."""
        if is_error:
            logger.warning(f"[Claude] Async wakeup error ({session_key}): {text}")
            return
        if _is_silent_reply(text):
            logger.info(f"[Claude] Async wakeup silent ({session_key}, heartbeat={was_heartbeat})")
            return
        logger.ai_response(f"[后台汇报] {text}", module=f"Claude({session_key})")
        await cls._announce_proactively(str(text), session_key=session_key)

    @classmethod
    async def _announce_proactively(cls, text: str, session_key: str | None = None):
        """Speak an unsolicited update (subagent result or heartbeat alert) gently with soft chime + LED 3.

        Coordinates cleanly with KWS, VAD, and active ClaudeConversationController so
        the speaker's own announcement NEVER leaks back into the microphone / ASR loop.
        """
        from core.ref import get_kws, get_speaker
        from core.wakeup_session import EventManager

        speaker = get_speaker()
        kws = get_kws()
        async with cls._get_tts_lock():
            ctrl = getattr(EventManager, "_claude_controller", None)
            ctrl_active = bool(ctrl and ctrl.is_active())
            suspended_ctrl = False

            if kws:
                kws.pause()

            if ctrl_active and hasattr(ctrl, "suspend_listening_for_tts"):
                try:
                    await ctrl.suspend_listening_for_tts()
                    suspended_ctrl = True
                except Exception as exc:
                    logger.debug(f"[Claude] suspend_listening_for_tts error: {exc}")
            else:
                from core.utils.base import is_audio_input_enabled

                if is_audio_input_enabled():
                    try:
                        await open_xiaoai_server.stop_recording()
                    except Exception:
                        pass

            try:
                cls.record_spoken_text(text)
                try:
                    await open_xiaoai_server.stop_playing()
                except Exception:
                    pass

                # Play gentle pre-announcement chime ("咚") so unexpected voice isn't startling
                pcm = cls._get_announce_pcm()
                if speaker and pcm:
                    try:
                        await speaker.play(buffer=pcm)
                        await asyncio.sleep(len(pcm) / _PCM_BYTES_PER_SEC + 0.08)
                    except Exception as exc:
                        logger.debug(f"[Claude] Announce chime error: {exc}")
                    finally:
                        try:
                            await open_xiaoai_server.stop_playing()
                        except Exception:
                            pass

                if speaker:
                    await speaker.run_shell(
                        "/bin/shut_led 41 2>/dev/null; /bin/shut_led 13 2>/dev/null; "
                        "/bin/shut_led 2 2>/dev/null; /bin/shut_led 9 2>/dev/null; "
                        "/bin/show_led 3 2>/dev/null; "
                        'ubus -t 1 call mic_audio set_event \'{"event":1,"value":2}\' >/dev/null 2>&1',
                        timeout=2000,
                    )
                await cls._play_response_with_tts(
                    text,
                    tts_speaker=cls.get_tts_speaker_for_session_key(session_key),
                )
            except Exception as exc:
                logger.error(f"[Claude] Proactive announcement failed: {exc}")
            finally:
                if speaker:
                    try:
                        await speaker.run_shell("/bin/shut_led 3 2>/dev/null", timeout=2000)
                    except Exception:
                        pass
                # Acoustic drain while mic is still OFF so room echo never leaks back into VAD/KWS
                await asyncio.sleep(0.32)
                if suspended_ctrl and ctrl and ctrl.is_active():
                    try:
                        await ctrl.resume_listening_after_tts()
                    except Exception as exc:
                        logger.debug(f"[Claude] resume_listening_after_tts error: {exc}")
                else:
                    from core.utils.base import is_audio_input_enabled

                    if is_audio_input_enabled():
                        try:
                            await open_xiaoai_server.start_recording()
                        except Exception:
                            pass
                    still_active = bool(
                        getattr(EventManager, "_claude_controller", None)
                        and EventManager._claude_controller.is_active()
                    )
                    if kws and not still_active:
                        try:
                            kws.resume(cooldown_seconds=0.45)
                        except TypeError:
                            kws.resume()

    @classmethod
    async def close(cls):
        for bg_task in (cls._heartbeat_task, cls._auto_compact_task):
            if bg_task and not bg_task.done():
                bg_task.cancel()
        cls._heartbeat_task = None
        cls._auto_compact_task = None

        for waiter in list(cls._response_events.values()):
            if not waiter.done():
                waiter.cancel()
        cls._response_events.clear()
        cls._response_texts.clear()
        cls._response_tts_speakers.clear()

        for session_proc in list(cls._processes.values()):
            await session_proc.stop()
        cls._processes.clear()

    @classmethod
    def is_connected(cls) -> bool:
        return cls.is_enabled()

    @classmethod
    def is_enabled(cls) -> bool:
        if not cls._initialized:
            cls.initialize_from_config()
        return cls._enabled

    @classmethod
    def set_session_key(cls, session_key: str):
        logger.info(
            f"[Claude] Session key updated: {cls._session_key!r} -> {session_key!r}"
        )
        cls._session_key = session_key

    @classmethod
    def get_status(cls) -> dict[str, Any]:
        proc = cls._processes.get(cls._session_key)
        ctx_tokens = proc.context_tokens if proc and proc.context_tokens > 0 else cls._seeded_context_tokens
        ctx_window = proc.context_window if proc else 0
        effective_threshold = cls._compute_compact_threshold(ctx_window)
        usage_pct = round(ctx_tokens * 100.0 / ctx_window, 1) if ctx_window > 0 else None
        idle_seconds = (
            int(time.time() - proc.last_user_activity_ts)
            if proc and proc.last_user_activity_ts > 0
            else None
        )
        return {
            "enabled": cls._enabled,
            "session_key": cls._session_key,
            "model": cls._model,
            "active_model": proc.model_active if proc else None,
            "effort": cls._effort,
            "permission_mode": cls._permission_mode,
            "config_dir": cls._config_dir or "~/.claude",
            "persona_path": cls._persona_path or None,
            "append_system_prompt_chars": len(cls._build_effective_system_prompt()),
            "process_running": bool(proc and proc.is_running()),
            "is_busy": bool(proc and proc.is_busy),
            "session_id": (
                (proc.session_id if proc and proc.session_id else None)
                or cls._persisted_sessions.get(cls._session_key)
            ),
            "active_tasks": list(proc.active_tasks.values()) if proc else [],
            "context": {
                "tokens": ctx_tokens,
                "window": ctx_window or None,
                "usage_pct": usage_pct,
                "compact_threshold": effective_threshold,
                "is_compacting": bool(proc and proc.is_compacting),
                "last_compact_at": proc.last_compact_at if proc else None,
                "idle_seconds": idle_seconds,
            },
            "auto_compact": {
                "enabled": cls._auto_compact_enabled,
                "idle_seconds": cls._auto_compact_idle_seconds,
                "threshold_ratio": cls._auto_compact_threshold_ratio,
                "max_tokens": cls._auto_compact_max_tokens,
            },
            "heartbeat": {
                "enabled": cls._heartbeat_enabled,
                "isolated": cls._heartbeat_isolated,
                "interval_seconds": cls._heartbeat_interval,
                "quiet_hours": list(cls._heartbeat_quiet_hours),
                "last_at": cls._last_heartbeat_at,
                "last_silent": cls._last_heartbeat_silent,
                "last_result": cls._last_heartbeat_result,
            },
        }

    @classmethod
    def is_busy(cls, session_key: str | None = None) -> bool:
        key = session_key or cls._session_key
        proc = cls._processes.get(key)
        return bool(proc and proc.is_running() and proc.is_busy)

    @classmethod
    def detach_foreground_waiter(cls, session_key: str | None = None):
        """Detach foreground turn waiter without killing Claude's thinking or background subagents."""
        key = session_key or cls._session_key
        proc = cls._processes.get(key)
        if proc and proc.active_turn_future and not proc.active_turn_future.done():
            proc.active_turn_future.cancel()
            proc.active_turn_future = None

    @classmethod
    async def wait_active_turn(cls, session_key: str | None = None) -> str | None:
        """Attach to an already running Claude turn (e.g. right after Steer) and await its reply."""
        key = session_key or cls._session_key
        proc = cls._processes.get(key)
        if not proc or not proc.is_running():
            return None
        loop = asyncio.get_running_loop()
        if proc.active_turn_future and not proc.active_turn_future.done():
            fut = proc.active_turn_future
        else:
            fut = loop.create_future()
            proc.active_turn_future = fut
        try:
            reply, sid, _is_error = await asyncio.wait_for(fut, timeout=cls._response_timeout)
            if sid:
                cls._on_session_id(key, sid)
            return reply
        except asyncio.TimeoutError:
            if proc.active_turn_future is fut:
                proc.active_turn_future = None
            return "这个任务耗时比较长，我先放在后台继续跑，完成后再主动提醒你。"
        except asyncio.CancelledError:
            if proc.active_turn_future is fut:
                proc.active_turn_future = None
            return None

    @classmethod
    async def steer(cls, text: str, session_key: str | None = None) -> bool:
        """Inject a non-destructive steer message into stdin while Claude is thinking/working."""
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            return False
        key = session_key or cls._session_key
        proc = cls._get_or_create_process(key)
        await cls._ensure_process(proc)
        proc.last_user_activity_ts = time.time()
        steered = f"[用户中途补充/调整] {text.strip()}"
        logger.user_speech(f"[Steer] {text}", module=f"Claude({key})")
        await proc.write_user_message(steered)
        return True

    @classmethod
    async def reset_session(cls, session_key: str | None = None):
        key = session_key or cls._session_key
        proc = cls._processes.pop(key, None)
        if proc:
            await proc.stop()
        cls._persisted_sessions.pop(key, None)
        cls._seeded_context_tokens = 0
        cls._save_persisted_sessions()
        logger.info(f"[Claude] Reset session for key={key}")

    @classmethod
    def get_tts_speaker_for_session_key(cls, session_key: str | None = None) -> str:
        key = (session_key or cls._session_key or "").strip()
        if key and key in cls._session_tts_speakers:
            return cls._session_tts_speakers[key]
        return cls._tts_speaker

    @classmethod
    async def send(
        cls,
        text: str,
        wait_response: bool = False,
        for_skill: bool = False,
    ) -> str | bool | None:
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            logger.warning("[Claude] Disabled, cannot send message")
            return False

        full_text = text
        prompt = cls._rule_prompt_for_skill if for_skill else cls._rule_prompt
        if prompt:
            full_text = text + "\n" + prompt

        if wait_response:
            run_id = await cls._send_and_track(full_text)
            if not run_id:
                return None
            return await cls._wait_response(run_id)

        run_id = await cls._send_and_track(full_text)
        return bool(run_id)

    @classmethod
    async def send_and_play_reply(cls, text: str) -> bool:
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            logger.warning("[Claude] Disabled, cannot send message")
            return False

        full_text = text
        if cls._rule_prompt:
            full_text = text + "\n" + cls._rule_prompt
        run_id = await cls._send_and_track(full_text)
        if not run_id:
            return False
        asyncio.create_task(cls._wait_and_play_response(run_id))
        return True

    @classmethod
    async def _send_and_track(cls, text: str) -> str | None:
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            logger.warning("[Claude] Disabled")
            return None

        run_id = str(uuid.uuid4())
        session_key = cls._session_key
        loop = asyncio.get_running_loop()
        cls._response_events[run_id] = loop.create_future()
        cls._response_texts[run_id] = ""
        cls._response_tts_speakers[run_id] = cls.get_tts_speaker_for_session_key(session_key)
        logger.user_speech(text, module=f"Claude({session_key})")
        asyncio.create_task(cls._run_claude_turn(run_id, session_key, text))
        return run_id

    @classmethod
    async def _wait_response(cls, run_id: str) -> str | None:
        event = cls._response_events.get(run_id)
        if not event:
            logger.warning(f"[Claude] No event found for run {run_id}")
            return None
        try:
            await asyncio.wait_for(event, timeout=cls._response_timeout + 5)
            return cls._response_texts.pop(run_id, "") or None
        except asyncio.TimeoutError:
            logger.warning(f"[Claude] Timeout waiting for response (runId: {run_id})")
            return None
        finally:
            cls._response_events.pop(run_id, None)
            cls._response_texts.pop(run_id, None)

    @classmethod
    def _extract_user_utterance(cls, text: str) -> str:
        raw = text
        if cls._rule_prompt and raw.endswith("\n" + cls._rule_prompt):
            raw = raw[: -(len(cls._rule_prompt) + 1)]
        return raw.strip()

    @classmethod
    def _get_or_create_process(cls, session_key: str) -> _ClaudeSessionProcess:
        proc = cls._processes.get(session_key)
        if proc is None:
            proc = _ClaudeSessionProcess(
                session_key,
                on_session_id=cls._on_session_id,
                on_unsolicited_result=cls._handle_unsolicited_result,
                on_compacting_started=cls._handle_compacting_started,
            )
            cls._processes[session_key] = proc
        return proc

    @classmethod
    def _build_effective_system_prompt(cls) -> str:
        parts: list[str] = []
        if cls._append_system_prompt:
            parts.append(cls._append_system_prompt)
        if cls._persona_path and os.path.isfile(cls._persona_path):
            try:
                with open(cls._persona_path, "r", encoding="utf-8") as f:
                    persona_txt = f.read().strip()
                if persona_txt:
                    parts.append("【当前人设与性格（来自 persona.md）】\n" + persona_txt)
            except Exception as exc:
                logger.warning(f"[Claude] Failed to read persona_path: {exc}")
        return "\n\n".join(parts)

    @classmethod
    async def schedule_reload(cls, session_key: str | None = None) -> dict[str, Any]:
        """Gracefully recycle the Claude subprocess (preserving session_id) so updated
        persona.md, skills, and subagents load cleanly without restarting the bridge."""
        key = session_key or cls._session_key
        proc = cls._processes.get(key)
        if not proc or not proc.is_running():
            return {"ok": True, "mode": "already_idle", "session_key": key}
        if proc.is_busy or (proc.active_turn_future and not proc.active_turn_future.done()):
            proc.reload_after_turn = True
            logger.info(f"[Claude] 🔄 Scheduled hot-reload after active turn finishes (key={key})")
            return {"ok": True, "mode": "deferred_after_turn", "session_key": key}
        await proc.stop()
        logger.info(f"[Claude] 🔄 Hot-reloaded idle Claude process (key={key})")
        return {"ok": True, "mode": "reloaded_now", "session_key": key}

    @classmethod
    async def _ensure_process(
        cls,
        session_proc: _ClaudeSessionProcess,
        *,
        force_fresh: bool = False,
    ):
        resume_id = None if force_fresh else cls._persisted_sessions.get(session_proc.session_key)
        await session_proc.ensure_started(
            magpie_bin=cls._magpie_bin,
            magpie_addr=cls._magpie_addr,
            config_dir=cls._config_dir,
            cwd=cls._cwd,
            permission_mode=cls._permission_mode,
            model=cls._model,
            effort=cls._effort,
            append_system_prompt=cls._build_effective_system_prompt(),
            extra_args=cls._extra_args,
            resume_session_id=resume_id,
        )

    @classmethod
    async def _run_claude_turn(cls, run_id: str, session_key: str, text: str):
        try:
            utterance = cls._extract_user_utterance(text)
            if any(kw in utterance for kw in cls._reset_keywords):
                await cls.reset_session(session_key)
                reply = "好的，已经开启新对话，请说。"
                cls._response_texts[run_id] = reply
                logger.ai_response(reply, module=f"Claude({session_key})")
                return

            session_proc = cls._get_or_create_process(session_key)
            session_proc.last_user_activity_ts = time.time()
            response_text = await cls._ask_with_recovery(session_proc, text)
            session_proc.last_user_activity_ts = time.time()
            if response_text:
                cls._response_texts[run_id] = response_text
                logger.ai_response(response_text, module=f"Claude({session_key})")
        except Exception as exc:
            cls.last_error = f"{type(exc).__name__}: {exc}"
            logger.error(f"[Claude] Turn failed: {cls.last_error}")
        finally:
            waiter = cls._response_events.get(run_id)
            if waiter and not waiter.done():
                waiter.get_loop().call_soon_threadsafe(waiter.set_result, None)

    @classmethod
    async def _ask_with_recovery(
        cls,
        session_proc: _ClaudeSessionProcess,
        text: str,
    ) -> str | None:
        session_key = session_proc.session_key
        tried_fresh = False

        for attempt in range(2):
            had_resume = bool(cls._persisted_sessions.get(session_key)) and not tried_fresh
            await cls._ensure_process(session_proc, force_fresh=tried_fresh)

            loop = asyncio.get_running_loop()
            turn_future = loop.create_future()
            session_proc.active_turn_future = turn_future
            try:
                await session_proc.write_user_message(text)
                reply, sid, is_error = await asyncio.wait_for(
                    turn_future, timeout=cls._response_timeout
                )
                if sid:
                    cls._on_session_id(session_key, sid)
                if is_error:
                    logger.warning(f"[Claude] Error result (attempt {attempt + 1}): {reply}")
                    if had_resume and attempt == 0:
                        await session_proc.stop()
                        cls._persisted_sessions.pop(session_key, None)
                        cls._save_persisted_sessions()
                        tried_fresh = True
                        continue
                return reply
            except asyncio.TimeoutError:
                session_proc.active_turn_future = None
                logger.warning(
                    f"[Claude] Turn timed out after {cls._response_timeout}s; keeping process alive for async completion"
                )
                return "这个任务耗时比较长，我先放在后台继续跑，完成后再主动提醒你。"
            except asyncio.CancelledError:
                if session_proc.active_turn_future is turn_future:
                    session_proc.active_turn_future = None
                logger.info("[Claude] Foreground wait detached; keeping Claude process alive")
                return None
            except Exception as exc:
                session_proc.active_turn_future = None
                logger.warning(f"[Claude] Subprocess error (attempt {attempt + 1}): {exc}")
                await session_proc.stop()
                if attempt == 0:
                    if had_resume:
                        cls._persisted_sessions.pop(session_key, None)
                        cls._save_persisted_sessions()
                        tried_fresh = True
                    continue
                raise
        return None

    @classmethod
    async def _wait_and_play_response(cls, run_id: str):
        try:
            response_text = await cls._wait_response(run_id)
            if response_text and not _is_silent_reply(response_text):
                async with cls._get_tts_lock():
                    await cls._play_response_with_tts(
                        response_text,
                        tts_speaker=cls._response_tts_speakers.get(run_id),
                    )
            elif not response_text:
                logger.warning(f"[Claude] No response text received for run {run_id}")
        finally:
            cls._response_tts_speakers.pop(run_id, None)

    @classmethod
    async def _play_response_with_tts(
        cls,
        text: str,
        tts_speaker: str | None = None,
        playback_token: int | None = None,
    ):
        from core.services.tts.router import TTSRouter

        resolved_tts_speaker = tts_speaker or cls.get_tts_speaker_for_session_key()
        await TTSRouter.play(
            text,
            configured_provider=cls._tts_provider,
            tts_speaker=resolved_tts_speaker,
            tts_speed=cls._tts_speed,
            playback_token=playback_token,
            log_prefix="Claude",
        )
