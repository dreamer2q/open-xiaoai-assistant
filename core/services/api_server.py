"""
HTTP API Server for XiaoZhi
Provides endpoints to play text/audio remotely
"""

import asyncio
import json
import os
import tempfile
from collections.abc import Coroutine
from typing import Any

import open_xiaoai_server
from aiohttp import web
from core.ref import get_speaker, get_xiaoai
from core.services.tts.doubao import DoubaoTTS
from core.utils.config import ConfigManager
from core.utils.logger import logger


class APIServer:
    """HTTP API Server to control XiaoZhi speaker remotely"""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080):
        self.host = host
        self.port = port
        self.config = ConfigManager.instance()
        self.app = web.Application()
        self.runner = None
        self.site = None
        self._setup_routes()

    def _setup_routes(self):
        """Setup API routes"""
        self.app.router.add_post("/api/play/text", self.handle_play_text)
        self.app.router.add_post("/api/play/url", self.handle_play_url)
        self.app.router.add_post("/api/play/file", self.handle_play_file)
        self.app.router.add_get("/api/status", self.handle_get_status)
        self.app.router.add_post("/api/wakeup", self.handle_wakeup)
        self.app.router.add_post("/api/interrupt", self.handle_stop)
        self.app.router.add_get("/api/health", self.handle_health)
        # TTS endpoints
        self.app.router.add_post("/api/tts/doubao", self.handle_tts_doubao)
        self.app.router.add_get("/api/tts/doubao_voices", self.handle_tts_voices)
        # Claude butler endpoints
        self.app.router.add_get("/api/claude/status", self.handle_claude_status)
        self.app.router.add_post("/api/claude/heartbeat", self.handle_claude_heartbeat)
        self.app.router.add_post("/api/claude/steer", self.handle_claude_steer)
        self.app.router.add_post("/api/claude/compact", self.handle_claude_compact)
        self.app.router.add_post("/api/claude/reload", self.handle_claude_reload)
        self.app.router.add_get("/api/startup/preview", self.handle_startup_preview)
        self.app.router.add_post("/api/startup/announce", self.handle_startup_announce)
        # Audio denoiser & speaker voiceprint endpoints
        self.app.router.add_get("/api/voiceprint/status", self.handle_voiceprint_status)
        self.app.router.add_post("/api/voiceprint/config", self.handle_voiceprint_config)
        self.app.router.add_post("/api/voiceprint/enroll", self.handle_voiceprint_enroll)
        self.app.router.add_post("/api/voiceprint/reset", self.handle_voiceprint_reset)
        # Harness router inspection & dry-run endpoints
        self.app.router.add_get("/api/harness/status", self.handle_harness_status)
        self.app.router.add_post("/api/harness/match", self.handle_harness_match)

    def _create_background_task(
        self,
        coro: Coroutine[Any, Any, Any],
        name: str,
    ) -> asyncio.Task:
        """Create a background task and log any unhandled exception."""
        task = asyncio.create_task(coro)

        def _log_task_result(done_task: asyncio.Task):
            try:
                done_task.result()
            except Exception as exc:
                logger.error(f"[APIServer] Background task failed ({name}): {exc}")

        task.add_done_callback(_log_task_result)
        return task

    async def start(self):
        """Start the HTTP server"""
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        logger.info(f"[APIServer] HTTP server started at http://{self.host}:{self.port}")

    async def stop(self):
        """Stop the HTTP server"""
        if self.runner:
            await self.runner.cleanup()
            logger.info("[APIServer] HTTP server stopped")

    # ============ Handlers ============

    async def handle_play_text(self, request: web.Request) -> web.Response:
        """
        POST /api/play/text
        Play text via TTS

        Request body:
            {
                "text": "你好",           # required
                "blocking": false,        # optional, default false
                "timeout": 60000          # optional, timeout in ms
            }
        """
        try:
            data = await request.json()
            text = data.get("text")

            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400
                )

            blocking = data.get("blocking", False)
            timeout = data.get("timeout", 10 * 60 * 1000)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            # Run in background to not block the response
            if blocking:
                result = await speaker.play(text=text, blocking=True, timeout=timeout)
                return web.json_response({"success": result})
            else:
                asyncio.create_task(speaker.play(text=text, blocking=False, timeout=timeout))
                return web.json_response({"success": True, "message": "Playing text in background"})

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(f"[APIServer] Error playing text: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_play_url(self, request: web.Request) -> web.Response:
        """
        POST /api/play/url
        Play audio from URL

        Request body:
            {
                "url": "http://example.com/audio.mp3",  # required
                "blocking": false,                       # optional, default false
                "timeout": 60000                         # optional, timeout in ms
            }
        """
        try:
            data = await request.json()
            url = data.get("url")

            if not url:
                return web.json_response(
                    {"success": False, "error": "Missing required field: url"},
                    status=400
                )

            blocking = data.get("blocking", False)
            timeout = data.get("timeout", 10 * 60 * 1000)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            if blocking:
                result = await speaker.play(url=url, blocking=True, timeout=timeout)
                return web.json_response({"success": result})
            else:
                asyncio.create_task(speaker.play(url=url, blocking=False, timeout=timeout))
                return web.json_response({"success": True, "message": "Playing URL in background"})

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(f"[APIServer] Error playing URL: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_play_file(self, request: web.Request) -> web.Response:
        """
        POST /api/play/file
        Upload and play audio file directly via audio buffer

        Request: multipart/form-data
            - file: audio file (required, mp3/wav/opus etc.)

        Query params:
            - blocking: true/false (optional, default false)
            - sample_rate: target sample rate in Hz (optional, default 24000, can be 48000, 44100, etc.)

        Response:
            {
                "success": true,
                "message": "File played"
            }
        """
        try:
            # Parse query params
            blocking = request.query.get("blocking", "false").lower() == "true"
            sample_rate = int(request.query.get("sample_rate", "24000"))

            reader = await request.multipart()

            # Get the file field
            field = await reader.next()
            if not field or field.name != "file":
                return web.json_response(
                    {"success": False, "error": "Missing required field: file"},
                    status=400
                )

            # Check filename
            filename = field.filename
            if not filename:
                return web.json_response(
                    {"success": False, "error": "No filename provided"},
                    status=400
                )

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            suffix = os.path.splitext(filename)[1] or ".mp3"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                total_size = 0
                while True:
                    chunk = await field.read_chunk(size=8192)
                    if not chunk:
                        break
                    temp_file.write(chunk)
                    total_size += len(chunk)
                temp_path = temp_file.name

            logger.info(f"[APIServer] Received file: {filename}, size: {total_size} bytes, blocking={blocking}, sample_rate={sample_rate}")
            logger.info(f"[APIServer] Saved upload to temp file: {temp_path}")

            async def play_audio():
                try:
                    success = await speaker.play_server_file(
                        temp_path,
                        blocking=True,
                        sample_rate=sample_rate,
                    )
                    if success:
                        logger.info(f"[APIServer] Finished playing: {filename}")
                    else:
                        logger.error(f"[APIServer] Error playing file: {filename}")
                    return success
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)

            if blocking:
                # Wait for playback to complete
                success = await play_audio()
                return web.json_response({
                    "success": success,
                    "message": f"Finished playing: {filename}",
                    "filename": filename,
                    "size": total_size,
                    "sample_rate": sample_rate
                })
            else:
                # Run in background
                asyncio.create_task(play_audio())
                return web.json_response({
                    "success": True,
                    "message": f"Playing file: {filename}",
                    "filename": filename,
                    "size": total_size,
                    "sample_rate": sample_rate
                })

        except Exception as e:
            logger.error(f"[APIServer] Error handling file upload: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_get_status(self, request: web.Request) -> web.Response:
        """
        GET /api/status
        Get current speaker status
        """
        try:
            speaker = get_speaker()

            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            status = await speaker.get_playing()

            return web.json_response({
                "success": True,
                "data": {
                    "status": status  # "playing", "paused", "idle"
                }
            })

        except Exception as e:
            logger.error(f"[APIServer] Error getting status: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_wakeup(self, request: web.Request) -> web.Response:
        """
        POST /api/wakeup
        Wake up the speaker

        Request body:
            {
                "silent": false   # optional, default false (audible wakeup)
            }
        """
        try:
            data = await request.json() if request.can_read_body else {}
            silent = data.get("silent", False)

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            result = await speaker.wake_up(awake=True, silent=silent)
            return web.json_response({"success": result})

        except Exception as e:
            logger.error(f"[APIServer] Error waking up: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_stop(self, request: web.Request) -> web.Response:
        """
        POST /api/interrupt
        Interrupt current playback
        """
        try:
            speaker = get_speaker()
            xiaoai = get_xiaoai()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            await speaker.stop_device_audio()
            # 停止连续对话
            if xiaoai:
                xiaoai.stop_conversation()

            return web.json_response({"success": True})

        except Exception as e:
            logger.error(f"[APIServer] Error interrupting: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_health(self, request: web.Request) -> web.Response:
        """
        GET /api/health
        Health check endpoint
        """
        xiaoai = get_xiaoai()
        conn = xiaoai.get_connection_state() if xiaoai and hasattr(xiaoai, "get_connection_state") else {}
        return web.json_response({
            "success": True,
            "data": {
                "status": "healthy",
                "speaker_ready": get_speaker() is not None,
                "speaker_connected": bool(conn.get("connected", False)),
                "connection": conn,
            }
        })

    async def handle_startup_preview(self, request: web.Request) -> web.Response:
        """GET /api/startup/preview - Dry-run startup announcement rendering & health context."""
        try:
            from core.services.startup_announce import StartupAnnouncer
            xiaoai = get_xiaoai()
            conn = xiaoai.get_connection_state() if xiaoai and hasattr(xiaoai, "get_connection_state") else {}
            is_reconnect = request.query.get("reconnect", "false").lower() in ("1", "true", "yes")
            data = await StartupAnnouncer.preview(
                peer_addr=str(conn.get("peer_addr", "")),
                is_reconnect=is_reconnect,
            )
            return web.json_response({"success": True, "data": data})
        except Exception as e:
            logger.error(f"[APIServer] Error previewing startup announcement: {e}")
            return web.json_response({"success": False, "error": str(e)}, status=500)

    async def handle_startup_announce(self, request: web.Request) -> web.Response:
        """POST /api/startup/announce - Trigger startup announcement (supports force / dry_run)."""
        try:
            payload = await request.json() if request.can_read_body else {}
            if not isinstance(payload, dict):
                payload = {}
            force = bool(payload.get("force", False))
            dry_run = bool(payload.get("dry_run", False))
            is_reconnect = bool(payload.get("reconnect", False))

            from core.services.startup_announce import StartupAnnouncer
            xiaoai = get_xiaoai()
            conn = xiaoai.get_connection_state() if xiaoai and hasattr(xiaoai, "get_connection_state") else {}
            res = await StartupAnnouncer.announce(
                peer_addr=str(conn.get("peer_addr", "")),
                is_reconnect=is_reconnect,
                force=force,
                dry_run=dry_run,
            )
            return web.json_response({"success": bool(res.get("ok", True)), "data": res})
        except Exception as e:
            logger.error(f"[APIServer] Error triggering startup announcement: {e}")
            return web.json_response({"success": False, "error": str(e)}, status=500)

    async def handle_tts_doubao(self, request: web.Request) -> web.Response:
        """
        POST /api/tts/doubao
        Synthesize text using Doubao (ByteDance Volcano) TTS and play it

        Request body:
            {
                "text": "你好",                    # required
                "app_id": "your_app_id",           # optional (uses config if not provided)
                "access_key": "your_access_key",   # optional (uses config if not provided)
                "resource_id": "your_resource_id", # optional (auto-detected based on speaker_id)
                "speaker_id": "zh_female_cancan_mars_bigtts",  # optional, default voice
                "speed": 1.0,                       # optional, 0.8-2.0
                "blocking": true,                   # optional, default false
                "emotion": "happy",                 # optional, emotion for multi-emotion speakers
                "context_texts": [                   # optional, only for 2.0 speakers (only first value effective)
                    "你可以说慢一点吗？",
                    "你可以用特别痛心的语气说话吗？",
                    "你能用骄傲的语气来说话吗？"
                ]
            }
        """
        speaker_id = "<unknown>"
        resource_id_for_log = "<unknown>"
        resolved_format = "<unknown>"
        blocking = False
        use_stream = False

        try:
            data = await request.json()
            text = data.get("text")

            if not text:
                return web.json_response(
                    {"success": False, "error": "Missing required field: text"},
                    status=400
                )

            # Get credentials from request or config
            tts_config = self.config.get_app_config("tts.doubao", {})

            app_id = data.get("app_id") or tts_config.get("app_id")
            access_key = data.get("access_key") or tts_config.get("access_key")
            # resource_id is now optional - will be auto-detected based on speaker
            resource_id = data.get("resource_id") or tts_config.get("resource_id")
            resource_id_for_log = resource_id or "<auto>"

            if not all([app_id, access_key]):
                return web.json_response(
                    {"success": False, "error": "Doubao TTS credentials not configured. Provide app_id and access_key in request or config.py"},
                    status=400
                )

            speaker_id = data.get("speaker_id") or data.get("speaker") or tts_config.get("default_speaker") or "zh_female_shuangkuaisisi_moon_bigtts"
            speed = float(data.get("speed", 1.0))
            blocking = data.get("blocking", False)
            context_texts = data.get("context_texts")  # Only supported for 2.0 speakers
            emotion = data.get("emotion")  # Emotion parameter for multi-emotion speakers

            speaker = get_speaker()
            if not speaker:
                return web.json_response(
                    {"success": False, "error": "Speaker not initialized"},
                    status=503
                )

            # Create TTS instance (auto-detects resource_id if not provided)
            tts = DoubaoTTS(
                app_id=app_id,
                access_key=access_key,
                resource_id=resource_id,
                speaker=speaker_id,
            )
            resolved_format = tts.resolve_audio_format(text)
            resource_id_for_log = tts.resource_id
            logger.info(
                f"[APIServer] Doubao TTS: speaker={speaker_id}, resource_id={tts.resource_id}, format={resolved_format}"
            )

            use_stream = tts_config.get("stream", False)
            if use_stream:
                async def play_tts_stream():
                    play_fn = (
                        open_xiaoai_server.tts_stream_play
                        if blocking
                        else open_xiaoai_server.tts_stream_play_background
                    )
                    await play_fn(
                        text,
                        app_id=app_id,
                        access_key=access_key,
                        resource_id=tts.resource_id,
                        speaker=speaker_id,
                        speed=speed,
                        format=resolved_format,
                        sample_rate=24000,
                        emotion=emotion,
                        context_texts=context_texts,
                    )

                if blocking:
                    await play_tts_stream()
                else:
                    await play_tts_stream()
            else:
                async def play_tts_audio():
                    play_fn = (
                        open_xiaoai_server.tts_play
                        if blocking
                        else open_xiaoai_server.tts_play_background
                    )
                    await play_fn(
                        text,
                        app_id=app_id,
                        access_key=access_key,
                        resource_id=tts.resource_id,
                        speaker=speaker_id,
                        speed=speed,
                        format=resolved_format,
                        sample_rate=24000,
                        emotion=emotion,
                        context_texts=context_texts,
                    )
                    logger.debug("[APIServer] Finished playing TTS audio")

                if blocking:
                    try:
                        await play_tts_audio()
                    except Exception as e:
                        return web.json_response(
                            {"success": False, "error": f"TTS playback failed: {str(e)}"},
                            status=500
                        )
                else:
                    await play_tts_audio()

            if blocking:
                return web.json_response({
                    "success": True,
                    "message": f"TTS played: {text[:50]}..." if len(text) > 50 else f"TTS played: {text}",
                    "speaker_id": speaker_id,
                })

            return web.json_response(
                {
                    "success": True,
                    "message": "TTS request accepted for background playback",
                    "speaker_id": speaker_id,
                    "accepted": True,
                    "blocking": False,
                },
                status=202,
            )

        except json.JSONDecodeError:
            return web.json_response(
                {"success": False, "error": "Invalid JSON"},
                status=400
            )
        except Exception as e:
            logger.error(
                f"[APIServer] Doubao TTS failed: "
                f"speaker={speaker_id}, resource_id={resource_id_for_log}, "
                f"format={resolved_format}, blocking={blocking}, stream={use_stream}, "
                f"error={type(e).__name__}: {e}"
            )
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_tts_voices(self, request: web.Request) -> web.Response:
        """
        GET /api/tts/doubao_voices
        Get available TTS voices for Doubao

        Query params:
            - version: "1.0", "2.0", or "all" (optional, default shows all)
        """
        try:
            tts_config = self.config.get_app_config("tts.doubao", {})
            resource_id = tts_config.get("resource_id", "")

            # Get version from query param or auto-detect from resource_id
            version = request.query.get("version", "all")

            if version == "2.0":
                voices = DoubaoTTS.VOICES_2_0
            elif version == "1.0":
                voices = DoubaoTTS.VOICES_1_0
            else:
                voices = DoubaoTTS.list_voices()
                # Add version info for all voices
                return web.json_response({
                    "success": True,
                    "data": {
                        "provider": "doubao",
                        "resource_id": resource_id,
                        "versions": {
                            "1.0": {
                                "count": len(DoubaoTTS.VOICES_1_0),
                                "description": "豆包语音合成模型1.0",
                                "voices": DoubaoTTS.VOICES_1_0
                            },
                            "2.0": {
                                "count": len(DoubaoTTS.VOICES_2_0),
                                "description": "豆包语音合成模型2.0 - 支持情感变化、指令遵循、ASMR",
                                "voices": DoubaoTTS.VOICES_2_0
                            }
                        },
                        "total_voices": len(voices)
                    }
                })

            return web.json_response({
                "success": True,
                "data": {
                    "provider": "doubao",
                    "version": version,
                    "resource_id": resource_id,
                    "voices": voices,
                    "count": len(voices)
                }
            })
        except Exception as e:
            logger.error(f"[APIServer] Error getting voices: {e}")
            return web.json_response(
                {"success": False, "error": str(e)},
                status=500
            )

    async def handle_claude_status(self, request: web.Request) -> web.Response:
        """GET /api/claude/status - Return Claude butler session, active tasks, and heartbeat state."""
        from core.claude import ClaudeManager

        return web.json_response({"success": True, "data": ClaudeManager.get_status()})

    async def handle_claude_heartbeat(self, request: web.Request) -> web.Response:
        """POST /api/claude/heartbeat - Manually trigger a Claude butler heartbeat check."""
        from core.claude import ClaudeManager

        body = {}
        if request.can_read_body:
            try:
                body = await request.json()
            except Exception:
                body = {}
        reason = str(body.get("reason", "manual") or "manual")
        extra_context = str(body.get("extra_context", "") or "")
        speak = bool(body.get("speak", True))
        result = await ClaudeManager.trigger_heartbeat(
            reason=reason,
            extra_context=extra_context,
            speak=speak,
        )
        return web.json_response({"success": bool(result.get("ok")), "data": result})

    async def handle_claude_steer(self, request: web.Request) -> web.Response:
        """POST /api/claude/steer - Inject a non-destructive steer message into the active Claude session."""
        from core.claude import ClaudeManager

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"success": False, "error": "Invalid JSON body"}, status=400)
        text = str(body.get("text", "") or "").strip()
        if not text:
            return web.json_response({"success": False, "error": "text is required"}, status=400)
        ok = await ClaudeManager.steer(text)
        return web.json_response({"success": ok, "data": {"steered": ok, "text": text}})

    async def handle_claude_compact(self, request: web.Request) -> web.Response:
        """POST /api/claude/compact - Trigger a silent context compact on the Claude butler session."""
        from core.claude import ClaudeManager

        body = {}
        if request.can_read_body:
            try:
                body = await request.json()
            except Exception:
                body = {}
        force = bool(body.get("force", True))
        instructions = str(body.get("instructions", "") or "")
        result = await ClaudeManager.trigger_compact(
            reason="manual",
            force=force,
            instructions=instructions,
        )
        return web.json_response({"success": bool(result.get("ok")), "data": result})

    async def handle_claude_reload(self, request: web.Request) -> web.Response:
        """POST /api/claude/reload - Hot-reload Claude subprocess (persona/skills/agents) without dropping speaker."""
        from core.claude import ClaudeManager

        result = await ClaudeManager.schedule_reload()
        return web.json_response({"success": bool(result.get("ok")), "data": result})

    async def handle_voiceprint_status(self, request: web.Request) -> web.Response:
        """GET /api/voiceprint/status - Return GTCRN denoiser & CAM++ voiceprint status and recent scores."""
        from core.services.audio.denoiser import SpeechDenoiser
        from core.services.audio.speaker_id import VoiceprintService

        return web.json_response(
            {
                "success": True,
                "data": {
                    "denoiser": SpeechDenoiser.get_status(),
                    "voiceprint": VoiceprintService.get_status(),
                },
            }
        )

    async def handle_voiceprint_config(self, request: web.Request) -> web.Response:
        """POST /api/voiceprint/config - Runtime tune denoiser and speaker verification parameters."""
        from core.services.audio.denoiser import SpeechDenoiser
        from core.services.audio.speaker_id import VoiceprintService

        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"success": False, "error": "Invalid JSON body"}, status=400
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"success": False, "error": "JSON object required"}, status=400
            )

        try:
            if "denoiser_enabled" in body or "mix_ratio" in body:
                SpeechDenoiser.set_runtime_override(
                    enabled=body.get("denoiser_enabled"),
                    mix_ratio=body.get("mix_ratio"),
                )
            if any(
                k in body
                for k in ("enabled", "mode", "threshold", "min_duration_seconds")
            ):
                VoiceprintService.set_runtime_override(
                    enabled=body.get("enabled"),
                    mode=body.get("mode"),
                    threshold=body.get("threshold"),
                    min_duration_seconds=body.get("min_duration_seconds"),
                )
        except ValueError as exc:
            return web.json_response(
                {"success": False, "error": str(exc)}, status=400
            )

        return web.json_response(
            {
                "success": True,
                "data": {
                    "denoiser": SpeechDenoiser.get_status(),
                    "voiceprint": VoiceprintService.get_status(),
                },
            }
        )

    async def handle_voiceprint_reset(self, request: web.Request) -> web.Response:
        """POST /api/voiceprint/reset - Remove a specific speaker or clear all voiceprints."""
        from core.services.audio.speaker_id import VoiceprintService

        body = {}
        if request.can_read_body:
            try:
                body = await request.json()
            except Exception:
                body = {}
        name = str(body.get("name", "") or "").strip()
        clear_all = bool(body.get("all", False))
        if clear_all or not name:
            removed = VoiceprintService.reset_all()
            return web.json_response(
                {"success": True, "data": {"removed_count": removed}}
            )
        ok = VoiceprintService.remove_speaker(name)
        return web.json_response(
            {"success": ok, "data": {"speaker": name, "removed": ok}}
        )

    async def handle_voiceprint_enroll(self, request: web.Request) -> web.Response:
        """POST /api/voiceprint/enroll - Trigger interactive voiceprint enrollment on the speaker."""
        from core.claude_conversation import ClaudeConversationController
        from core.services.audio.speaker_id import VoiceprintService
        from core.wakeup_session import EventManager

        vp_status = VoiceprintService.get_status()
        if vp_status.get("enrollment", {}).get("active"):
            return web.json_response(
                {"success": False, "error": "Voiceprint enrollment is already in progress"},
                status=409,
            )
        active_ctrl = getattr(EventManager, "_claude_controller", None)
        if active_ctrl and active_ctrl.is_active():
            return web.json_response(
                {"success": False, "error": "Conversation is active; say '录入声纹' on speaker"},
                status=409,
            )
        ctrl = ClaudeConversationController()
        self._create_background_task(
            ctrl.start_standalone_voiceprint_enrollment(),
            name="voiceprint-enroll",
        )
        return web.json_response(
            {
                "success": True,
                "data": {"started": True, "message": "Voiceprint enrollment started on speaker"},
            }
        )

    async def handle_harness_status(self, request: web.Request) -> web.Response:
        """GET /api/harness/status - Return compiled HarnessRouter rules and stats."""
        from core.services.harness import HarnessRouter

        return web.json_response({"success": True, "data": HarnessRouter.get_status()})

    async def handle_harness_match(self, request: web.Request) -> web.Response:
        """POST /api/harness/match - Dry-run an utterance against HarnessRouter."""
        from core.services.harness import HarnessRouter

        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"success": False, "error": "Invalid JSON body"},
                status=400,
            )
        text = str(body.get("text", "") or "").strip()
        if not text:
            return web.json_response(
                {"success": False, "error": "Missing required field: text"},
                status=400,
            )
        record_stats = bool(body.get("record_stats", False))
        decision = HarnessRouter.match(text, record_stats=record_stats)
        return web.json_response({"success": True, "data": decision.to_dict()})
