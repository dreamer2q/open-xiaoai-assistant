"""Claude Code (via magpie) full-duplex native backend manager.

Key capabilities:
  1. Persistent `magpie claude run -p --input-format stream-json --output-format stream-json`
     subprocess per session_key with a continuous background stdout event loop.
  2. Automatic session_id persistence & `--resume` recovery across restarts.
  3. Non-blocking mid-turn `steer()` injection into stdin without cancelling thinking.
  4. Native background task / Subagent tracking (`task_started`, `task_progress`,
     `background_tasks_changed`, `task_notification`) and automatic proactive TTS
     announcement when a background subagent finishes asynchronously.
  5. Periodic Heartbeat scheduler (default 30 min): sends `[HEARTBEAT]` to Claude;
     replies matching `HEARTBEAT_OK` are silently ignored, while important alerts
     are spoken via the XiaoAI speaker.
"""

import asyncio
import datetime
import json
import os
import re
import uuid
from typing import Any, Callable, Coroutine

from core.utils.base import get_env
from core.utils.config import ConfigManager
from core.utils.logger import logger

_STREAM_READER_LIMIT = 10 * 1024 * 1024  # 10 MiB per NDJSON line
_SILENT_SENTINELS = frozenset({"HEARTBEAT_OK", "NOOP", "SILENT", "[SILENT]", "[NOOP]"})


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


class _ClaudeSessionProcess:
    """Manages one persistent full-duplex Claude Code stream-json subprocess."""

    def __init__(
        self,
        session_key: str,
        on_session_id: Callable[[str, str], None],
        on_unsolicited_result: Callable[[str, str | None, bool, bool], Coroutine[Any, Any, None]],
    ):
        self.session_key = session_key
        self._on_session_id = on_session_id
        self._on_unsolicited_result = on_unsolicited_result

        self.proc: asyncio.subprocess.Process | None = None
        self.stdout_task: asyncio.Task | None = None
        self.stderr_task: asyncio.Task | None = None
        self._stdin_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()

        self.session_id: str | None = None
        self.model_active: str | None = None
        self.stderr_tail: list[str] = []

        # Full-duplex turn tracking
        self.active_turn_future: asyncio.Future | None = None
        self.active_heartbeat_future: asyncio.Future | None = None
        self.is_busy: bool = False
        self.active_tasks: dict[str, dict[str, Any]] = {}
        self._assistant_chunks: list[str] = []
        self._pending_heartbeat: bool = False

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def ensure_started(
        self,
        *,
        magpie_bin: str,
        magpie_addr: str,
        cwd: str,
        permission_mode: str,
        model: str,
        effort: str,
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
                cwd=cwd,
                permission_mode=permission_mode,
                model=model,
                effort=effort,
                extra_args=extra_args,
                resume_session_id=resume_session_id,
            )

    async def _start_unlocked(
        self,
        *,
        magpie_bin: str,
        magpie_addr: str,
        cwd: str,
        permission_mode: str,
        model: str,
        effort: str,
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
        if resume_session_id:
            cmd.extend(["--resume", resume_session_id])
        if extra_args:
            cmd.extend(extra_args)

        env = os.environ.copy()
        if magpie_addr:
            env["MAGPIE_ADDR"] = magpie_addr
        extra_path = f"{os.path.expanduser('~/.local/bin')}:/opt/homebrew/bin:/usr/local/bin"
        current_path = env.get("PATH", "")
        if extra_path not in current_path:
            env["PATH"] = f"{extra_path}:{current_path}" if current_path else extra_path

        self.stderr_tail.clear()
        self.active_tasks.clear()
        self._assistant_chunks.clear()
        self.is_busy = False
        self._pending_heartbeat = False

        logger.info(
            f"[Claude] Starting session process key={self.session_key} "
            f"cwd={cwd} model={model or '<default>'} effort={effort or '<default>'} "
            f"perm={permission_mode} resume={resume_session_id or '<new>'}"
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
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self.stderr_tail.append(line)
                if len(self.stderr_tail) > 30:
                    del self.stderr_tail[:-30]
                logger.debug(f"[Claude stderr:{self.session_key}] {line}")
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug(f"[Claude stderr:{self.session_key}] drain error: {exc}")

    async def _read_stdout_loop(self):
        """Continuous reader handling foreground turns, async subagent wakeups, and heartbeats."""
        proc = self.proc
        if not proc or not proc.stdout:
            return
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    rc = await proc.wait()
                    tail = " | ".join(self.stderr_tail[-5:])
                    err_msg = f"Claude process exited (code={rc}): {tail}"
                    logger.warning(f"[Claude] {err_msg}")
                    self.is_busy = False
                    self.active_tasks.clear()
                    self._fail_pending_futures(RuntimeError(err_msg))
                    break

                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if not line.startswith("{"):
                    logger.debug(f"[Claude stdout:{self.session_key}] {line}")
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug(f"[Claude stdout:{self.session_key}] non-json: {line[:120]}")
                    continue

                self._handle_event(event)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(f"[Claude] stdout reader error: {type(exc).__name__}: {exc}")
            self.is_busy = False
            self._fail_pending_futures(exc)

    def _fail_pending_futures(self, exc: Exception):
        for fut in (self.active_turn_future, self.active_heartbeat_future):
            if fut and not fut.done():
                fut.set_exception(exc)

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
            elif subtype == "background_tasks_changed":
                tasks = event.get("tasks") or []
                new_map: dict[str, dict[str, Any]] = {}
                for t in tasks:
                    if isinstance(t, dict) and t.get("task_id"):
                        new_map[str(t["task_id"])] = {
                            "task_id": str(t["task_id"]),
                            "task_type": t.get("task_type", ""),
                            "subagent_type": t.get("subagent_type", ""),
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
            # Only accumulate parent assistant text, ignoring internal subagent messages
            if event.get("parent_tool_use_id") is not None:
                return
            msg = event.get("message")
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            txt = block.get("text", "")
                            if txt:
                                self._assistant_chunks.append(txt)

        elif ev_type == "result":
            self.is_busy = False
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
                return

            # 2. Heartbeat turn waiting?
            if self.active_heartbeat_future and not self.active_heartbeat_future.done():
                fut = self.active_heartbeat_future
                self.active_heartbeat_future = None
                self._pending_heartbeat = False
                fut.set_result((final_text, self.session_id, is_error))
                return

            # 3. Unsolicited async wakeup (e.g., background subagent finished after user turn ended)
            was_hb = self._pending_heartbeat
            self._pending_heartbeat = False
            asyncio.create_task(
                self._on_unsolicited_result(self.session_key, final_text, is_error, was_hb)
            )

    async def stop(self):
        proc = self.proc
        self.proc = None
        self.is_busy = False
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
    """Native Claude Code backend manager for open-xiaoai-bridge."""

    XIAOAI_TTS_SPEAKER = "xiaoai"

    _initialized = False
    _reload_listener_registered = False
    _enabled = False

    _magpie_bin = os.path.expanduser("~/.local/bin/magpie")
    _magpie_addr = "127.0.0.1:3426"
    _cwd = os.path.expanduser("~/services/ai-butler")
    _sessions_path = os.path.expanduser("~/services/ai-butler/sessions.json")
    _permission_mode = "bypassPermissions"
    _model = "auto/deepseek-v4.1-flash"
    _effort = "low"
    _extra_args: list[str] = []
    _session_key = "agent:butler:open-xiaoai-bridge"
    _response_timeout = 300
    _reset_keywords: list[str] = ["开启新对话", "新开对话", "重置对话"]
    _tts_provider: str | None = None
    _tts_speaker = "xiaoai"
    _session_tts_speakers: dict[str, str] = {}
    _tts_speed = 1.0
    _rule_prompt = ""
    _rule_prompt_for_skill = ""

    # Heartbeat config & state
    _heartbeat_enabled = True
    _heartbeat_interval = 1800
    _heartbeat_quiet_hours: tuple[int, int] = (23, 8)
    _heartbeat_task: asyncio.Task | None = None
    _last_heartbeat_at: str | None = None
    _last_heartbeat_result: str | None = None
    _last_heartbeat_silent: bool | None = None

    _processes: dict[str, _ClaudeSessionProcess] = {}
    _persisted_sessions: dict[str, str] = {}
    _response_events: dict[str, asyncio.Future] = {}
    _response_texts: dict[str, str] = {}
    _response_tts_speakers: dict[str, str | None] = {}
    _tts_lock: asyncio.Lock | None = None
    last_error: str | None = None

    @classmethod
    def _get_tts_lock(cls) -> asyncio.Lock:
        if cls._tts_lock is None:
            cls._tts_lock = asyncio.Lock()
        return cls._tts_lock

    @classmethod
    def initialize_from_config(cls, enabled: bool | None = None):
        logger.info("[Claude] Initializing from config...")
        cls.reload_from_config(enabled=enabled)
        cls._load_persisted_sessions()
        cls._initialized = True

    @classmethod
    def reload_from_config(cls, enabled: bool | None = None):
        config_manager = ConfigManager.instance()
        if not cls._reload_listener_registered:
            config_manager.add_reload_listener(
                lambda _old, _new: cls.reload_from_config()
            )
            cls._reload_listener_registered = True

        config = config_manager.get_app_config("claude", {})

        if enabled is not None:
            cls._enabled = enabled
        else:
            env_enabled = get_env("CLAUDE_ENABLE")
            cls._enabled = (
                env_enabled.lower() in ("1", "true", "yes")
                if env_enabled is not None
                else False
            )

        cls._magpie_bin = os.path.expanduser(
            str(config.get("magpie_bin", "~/.local/bin/magpie") or "~/.local/bin/magpie")
        )
        cls._magpie_addr = str(config.get("magpie_addr", "127.0.0.1:3426") or "").strip()
        cls._cwd = os.path.expanduser(
            str(config.get("cwd", "~/services/ai-butler") or "~/services/ai-butler")
        )
        cls._sessions_path = os.path.expanduser(
            str(
                config.get("sessions_path", "~/services/ai-butler/sessions.json")
                or "~/services/ai-butler/sessions.json"
            )
        )
        cls._permission_mode = str(config.get("permission_mode", "bypassPermissions") or "").strip()
        cls._model = str(config.get("model", "") or "").strip()
        cls._effort = str(config.get("effort", "") or "").strip()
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
            else []
        )

        hb = config.get("heartbeat", {}) if isinstance(config.get("heartbeat"), dict) else {}
        cls._heartbeat_enabled = bool(hb.get("enabled", True))
        cls._heartbeat_interval = max(60, int(hb.get("interval_seconds", 1800)))
        qh = hb.get("quiet_hours", [23, 8])
        if isinstance(qh, (list, tuple)) and len(qh) == 2:
            cls._heartbeat_quiet_hours = (int(qh[0]), int(qh[1]))
        else:
            cls._heartbeat_quiet_hours = (23, 8)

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

        if cls._enabled:
            logger.info(
                f"[Claude] Enabled, cwd={cls._cwd}, model={cls._model or '<default>'}, "
                f"effort={cls._effort or '<default>'}, perm={cls._permission_mode}, "
                f"heartbeat={cls._heartbeat_enabled}({cls._heartbeat_interval}s)"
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
        return cls._enabled

    @classmethod
    def _start_heartbeat_scheduler(cls):
        if cls._heartbeat_task and not cls._heartbeat_task.done():
            return
        cls._heartbeat_task = asyncio.create_task(cls._heartbeat_loop())
        logger.info(
            f"[Claude] 💓 Heartbeat scheduler started (every {cls._heartbeat_interval}s, "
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
    async def trigger_heartbeat(
        cls,
        *,
        reason: str = "manual",
        extra_context: str = "",
        speak: bool = True,
    ) -> dict[str, Any]:
        """Send a heartbeat tick to the main Claude butler session.

        Claude may reply `HEARTBEAT_OK` to stay silent, or reply with a short
        spoken reminder which will be announced via the XiaoAI speaker.
        """
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            return {"ok": False, "error": "Claude backend disabled"}

        session_key = cls._session_key
        session_proc = cls._get_or_create_process(session_key)

        if session_proc.active_turn_future and not session_proc.active_turn_future.done():
            logger.info("[Claude] 💓 Heartbeat skipped (foreground turn active)")
            return {"ok": True, "skipped": True, "reason": "foreground_turn_active"}
        if session_proc.active_heartbeat_future and not session_proc.active_heartbeat_future.done():
            return {"ok": True, "skipped": True, "reason": "heartbeat_already_running"}

        now = datetime.datetime.now()
        quiet = cls._is_in_quiet_hours(now)
        weekday_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        time_str = f"{now.strftime('%Y-%m-%d %H:%M')}（{weekday_names[now.weekday()]}）"
        tasks_summary = (
            "无"
            if not session_proc.active_tasks
            else "；".join(
                f"{t.get('description') or tid}({t.get('status')})"
                for tid, t in session_proc.active_tasks.items()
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

        logger.info(f"[Claude] 💓 Triggering heartbeat (reason={reason}, quiet={quiet})")
        try:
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
                "silent": silent,
                "reply": reply,
                "quiet_hours": quiet,
                "timestamp": cls._last_heartbeat_at,
            }
        except Exception as exc:
            session_proc.active_heartbeat_future = None
            session_proc._pending_heartbeat = False
            logger.warning(f"[Claude] Heartbeat failed: {type(exc).__name__}: {exc}")
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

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
        """Speak an unsolicited update (subagent result or heartbeat alert) safely."""
        from core.ref import get_speaker

        speaker = get_speaker()
        async with cls._get_tts_lock():
            try:
                if speaker:
                    await speaker.run_shell("/bin/show_led 3 2>/dev/null", timeout=2000)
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

    @classmethod
    async def close(cls):
        if cls._heartbeat_task and not cls._heartbeat_task.done():
            cls._heartbeat_task.cancel()
        cls._heartbeat_task = None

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
        return {
            "enabled": cls._enabled,
            "session_key": cls._session_key,
            "model": cls._model,
            "effort": cls._effort,
            "permission_mode": cls._permission_mode,
            "process_running": bool(proc and proc.is_running()),
            "is_busy": bool(proc and proc.is_busy),
            "session_id": (
                (proc.session_id if proc and proc.session_id else None)
                or cls._persisted_sessions.get(cls._session_key)
            ),
            "active_tasks": list(proc.active_tasks.values()) if proc else [],
            "heartbeat": {
                "enabled": cls._heartbeat_enabled,
                "interval_seconds": cls._heartbeat_interval,
                "quiet_hours": list(cls._heartbeat_quiet_hours),
                "last_at": cls._last_heartbeat_at,
                "last_silent": cls._last_heartbeat_silent,
                "last_result": cls._last_heartbeat_result,
            },
        }

    @classmethod
    async def reset_session(cls, session_key: str | None = None):
        target_key = session_key or cls._session_key
        proc = cls._processes.pop(target_key, None)
        if proc:
            await proc.stop()
        if target_key in cls._persisted_sessions:
            cls._persisted_sessions.pop(target_key, None)
            cls._save_persisted_sessions()
        logger.info(f"[Claude] Session reset: {target_key}")

    @classmethod
    def get_tts_speaker_for_session_key(cls, session_key: str | None = None) -> str | None:
        target_session_key = session_key or cls._session_key
        return cls._session_tts_speakers.get(target_session_key) or cls._tts_speaker

    @classmethod
    def is_busy(cls, session_key: str | None = None) -> bool:
        target_key = session_key or cls._session_key
        proc = cls._processes.get(target_key)
        return bool(proc and proc.is_running() and proc.is_busy)

    @classmethod
    def detach_foreground_waiter(cls, session_key: str | None = None):
        """Detach foreground turn waiter without killing Claude (e.g. XiaoAI took over speaker)."""
        target_key = session_key or cls._session_key
        proc = cls._processes.get(target_key)
        if proc and proc.active_turn_future and not proc.active_turn_future.done():
            proc.active_turn_future.cancel()
            proc.active_turn_future = None
            logger.info(f"[Claude] Detached foreground waiter for {target_key}; Claude continues running")

    @classmethod
    async def wait_active_turn(cls, session_key: str | None = None, timeout: float | None = None) -> str | None:
        """Attach to an already-running Claude turn and wait for its result."""
        target_key = session_key or cls._session_key
        proc = cls._processes.get(target_key)
        if not proc or not proc.is_running():
            return None
        loop = asyncio.get_running_loop()
        if proc.active_turn_future and not proc.active_turn_future.done():
            fut = proc.active_turn_future
        else:
            fut = loop.create_future()
            proc.active_turn_future = fut
        try:
            reply, sid, _is_error = await asyncio.wait_for(
                fut, timeout=timeout or cls._response_timeout
            )
            if sid:
                cls._on_session_id(target_key, sid)
            if reply:
                logger.ai_response(reply, module=f"Claude({target_key})")
            return reply
        except asyncio.CancelledError:
            if proc.active_turn_future is fut:
                proc.active_turn_future = None
            raise
        except asyncio.TimeoutError:
            if proc.active_turn_future is fut:
                proc.active_turn_future = None
            return "这个任务耗时比较长，我先放在后台继续跑，完成后再主动提醒你。"

    @classmethod
    async def steer(cls, text: str, session_key: str | None = None) -> bool:
        """Non-destructively inject a new user message into an active Claude session."""
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            return False
        target_key = session_key or cls._session_key
        session_proc = cls._get_or_create_process(target_key)
        await cls._ensure_process(session_proc)

        full_text = text.strip()
        if cls._rule_prompt and cls._rule_prompt not in full_text:
            full_text = full_text + "\n" + cls._rule_prompt
        logger.user_speech(f"[Steer] {text.strip()}", module=f"Claude({target_key})")
        await session_proc.write_user_message(full_text)
        return True

    @classmethod
    async def send(cls, text: str, wait_response: bool = False) -> str | None:
        run_id = await cls._send_and_track(text)
        if run_id is None:
            return None
        if not wait_response:
            asyncio.create_task(cls._wait_response(run_id))
            return run_id
        try:
            return await cls._wait_response(run_id)
        finally:
            cls._response_tts_speakers.pop(run_id, None)

    @classmethod
    async def send_and_play_reply(cls, text: str, wait_response: bool = False) -> str | None:
        run_id = await cls._send_and_track(text)
        if run_id is None:
            return None
        if not wait_response:
            asyncio.create_task(cls._wait_and_play_response(run_id))
            return run_id
        try:
            response_text = await cls._wait_response(run_id)
            if response_text and not _is_silent_reply(response_text):
                async with cls._get_tts_lock():
                    await cls._play_response_with_tts(
                        response_text,
                        tts_speaker=cls._response_tts_speakers.get(run_id),
                    )
            return response_text
        finally:
            cls._response_tts_speakers.pop(run_id, None)

    @classmethod
    async def _send_and_track(cls, text: str) -> str | None:
        if not cls._initialized:
            cls.initialize_from_config()
        if not cls._enabled:
            logger.warning("[Claude] send called but backend is disabled")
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
            )
            cls._processes[session_key] = proc
        return proc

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
            cwd=cls._cwd,
            permission_mode=cls._permission_mode,
            model=cls._model,
            effort=cls._effort,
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
            response_text = await cls._ask_with_recovery(session_proc, text)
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
