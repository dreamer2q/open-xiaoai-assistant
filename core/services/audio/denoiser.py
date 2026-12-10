"""Speech denoising service powered by Sherpa-ONNX GTCRN.

Config (APP_CONFIG["denoiser"]):
    {
        "enabled": True,
        "model": "gtcrn_simple.onnx",  # relative to core/models/ or absolute path
        "num_threads": 2,
        "provider": "cpu",
        "mix_ratio": 1.0,              # 1.0 = full denoised, <1.0 blends with original
    }
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.utils.config import ConfigManager
from core.utils.logger import logger

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_GTCRN_MODEL = "gtcrn_simple.onnx"


def _resolve_model_path(model_cfg: str) -> Path:
    raw = str(model_cfg or DEFAULT_GTCRN_MODEL).strip()
    p = Path(os.path.expanduser(raw))
    if p.is_absolute():
        return p
    return MODELS_DIR / p


class _SpeechDenoiser:
    def __init__(self):
        self._lock = threading.Lock()
        self._denoiser = None
        self._loaded_model_path: Optional[str] = None
        self._load_failed_path: Optional[str] = None
        self._load_time_ms: float = 0.0
        self._last_latency_ms: float = 0.0
        self._total_calls: int = 0
        self._last_error: Optional[str] = None
        self._runtime_overrides: dict[str, Any] = {}

    def _get_config(self) -> dict[str, Any]:
        cfg = ConfigManager.instance().get_app_config("denoiser", {}) or {}
        if not isinstance(cfg, dict):
            cfg = {}
        merged = dict(cfg)
        merged.update(self._runtime_overrides)
        return merged

    def is_enabled(self) -> bool:
        return bool(self._get_config().get("enabled", False))

    def set_runtime_override(
        self,
        *,
        enabled: Optional[bool] = None,
        mix_ratio: Optional[float] = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self._runtime_overrides["enabled"] = bool(enabled)
        if mix_ratio is not None:
            ratio = max(0.0, min(1.0, float(mix_ratio)))
            self._runtime_overrides["mix_ratio"] = ratio
        if self.is_enabled():
            self.ensure_loaded()
        return self.get_status()

    def ensure_loaded(self) -> bool:
        cfg = self._get_config()
        if not bool(cfg.get("enabled", False)):
            return False

        model_path = _resolve_model_path(cfg.get("model", DEFAULT_GTCRN_MODEL))
        model_path_str = str(model_path)

        with self._lock:
            if self._denoiser is not None and self._loaded_model_path == model_path_str:
                return True
            if self._load_failed_path == model_path_str:
                return False

            if not model_path.exists():
                self._load_failed_path = model_path_str
                self._last_error = f"GTCRN model not found: {model_path_str}"
                logger.warning(f"[Denoiser] ⚠️ {self._last_error}")
                return False

            try:
                import sherpa_onnx

                t0 = time.perf_counter()
                num_threads = max(1, int(cfg.get("num_threads", 2)))
                provider = str(cfg.get("provider", "cpu") or "cpu")
                sd_cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                    model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                        gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                            model=model_path_str
                        ),
                        num_threads=num_threads,
                        provider=provider,
                    )
                )
                self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(sd_cfg)
                self._loaded_model_path = model_path_str
                self._load_failed_path = None
                self._last_error = None
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                logger.info(
                    f"🧹 Denoiser: GTCRN 语音降噪模型已加载 "
                    f"(模型={model_path.name}, 线程={num_threads}, 耗时={self._load_time_ms}ms)",
                    module="Denoiser",
                )
                return True
            except Exception as exc:
                self._load_failed_path = model_path_str
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.error(f"[Denoiser] 加载 GTCRN 失败，已降级为直通: {self._last_error}")
                return False

    def denoise_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
        """Denoise 16-bit signed mono PCM bytes. Falls back to input bytes on any error."""
        if not pcm_bytes:
            return pcm_bytes

        cfg = self._get_config()
        if not bool(cfg.get("enabled", False)):
            return pcm_bytes

        if not self.ensure_loaded():
            return pcm_bytes

        mix_ratio = max(0.0, min(1.0, float(cfg.get("mix_ratio", 1.0))))
        if mix_ratio <= 0.0:
            return pcm_bytes

        try:
            # Ensure even byte length for int16 view
            valid_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
            if valid_len <= 0:
                return pcm_bytes

            samples_in = np.frombuffer(pcm_bytes[:valid_len], dtype=np.int16).astype(
                np.float32
            ) / 32768.0
            if samples_in.size == 0:
                return pcm_bytes

            t0 = time.perf_counter()
            with self._lock:
                if self._denoiser is None:
                    return pcm_bytes
                result = self._denoiser(samples_in, int(sample_rate))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            out = np.asarray(result.samples, dtype=np.float32)
            if out.size == 0:
                return pcm_bytes

            if mix_ratio < 0.999:
                n = min(samples_in.size, out.size)
                out = mix_ratio * out[:n] + (1.0 - mix_ratio) * samples_in[:n]

            out_i16 = np.clip(out * 32768.0, -32768.0, 32767.0).astype(np.int16)
            self._last_latency_ms = latency_ms
            self._total_calls += 1
            self._last_error = None
            return out_i16.tobytes()
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"[Denoiser] 降噪处理异常，已回退原始音频: {self._last_error}")
            return pcm_bytes

    def get_status(self) -> dict[str, Any]:
        cfg = self._get_config()
        model_path = _resolve_model_path(cfg.get("model", DEFAULT_GTCRN_MODEL))
        return {
            "enabled": bool(cfg.get("enabled", False)),
            "loaded": self._denoiser is not None,
            "model": model_path.name,
            "model_path": str(model_path),
            "model_exists": model_path.exists(),
            "mix_ratio": max(0.0, min(1.0, float(cfg.get("mix_ratio", 1.0)))),
            "load_time_ms": self._load_time_ms,
            "last_latency_ms": self._last_latency_ms,
            "total_calls": self._total_calls,
            "last_error": self._last_error,
        }


SpeechDenoiser = _SpeechDenoiser()
