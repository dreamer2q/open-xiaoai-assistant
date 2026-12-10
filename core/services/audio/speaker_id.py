"""Speaker verification (voiceprint) service powered by Sherpa-ONNX CAM++.

Config (APP_CONFIG["speaker_verification"]):
    {
        "enabled": True,
        "model": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "num_threads": 2,
        "provider": "cpu",
        "profiles_path": "/path/to/voiceprints.json",
        "default_speaker": "owner",
        "threshold": 0.48,
        "min_duration_seconds": 0.8,
        "mode": "filter",           # "filter" (reject non-owner) | "observe" (log score only)
        "allow_unregistered": True, # pass through when no speaker has enrolled yet
        "enroll_samples_required": 3,
        "enroll_phrases": [...],
        "enroll_keywords": ["录入声纹", "注册声纹", "重新录入声纹", "更新声纹"],
        "reset_keywords": ["删除声纹", "清空声纹", "重置声纹"],
    }
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.utils.config import ConfigManager
from core.utils.logger import logger

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_SV_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
DEFAULT_PROFILES_PATH = Path.home() / ".open-xiaoai-bridge" / "voiceprints.json"

DEFAULT_ENROLL_PHRASES = [
    "星期五，今天天气怎么样",
    "我是你的主人，帮我记一下待办",
    "房间里有人说话时请只听我的",
]
DEFAULT_ENROLL_KEYWORDS = [
    "录入声纹", "重新录入声纹", "注册声纹", "更新声纹", "录声纹", "重录声纹", "录制声纹",
]
DEFAULT_TEST_KEYWORDS = [
    "测试声纹", "验证声纹", "检查声纹", "声纹测试", "声纹验证", "声纹状态", "查看声纹", "试试声纹", "测一下声纹",
]
DEFAULT_RESET_KEYWORDS = ["删除声纹", "清空声纹", "重置声纹"]

_PUNCT_STRIP = "，。！？、,.!?；;：: “”\"'()（）[]【】\t\r\n"


def _normalize_vp_command(text: str) -> str:
    """Normalize common Paraformer homophones for voiceprint commands."""
    s = str(text or "").strip().strip(_PUNCT_STRIP).replace(" ", "").lower()
    for wrong in ("声文", "声闻", "生文", "生纹", "森文", "森纹", "深文", "深纹"):
        s = s.replace(wrong, "声纹")
    for wrong in ("路入", "鹿入", "录如"):
        s = s.replace(wrong, "录入")
    return s


def _resolve_model_path(model_cfg: str) -> Path:
    raw = str(model_cfg or DEFAULT_SV_MODEL).strip()
    p = Path(os.path.expanduser(raw))
    if p.is_absolute():
        return p
    return MODELS_DIR / p


def _l2_normalize(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return arr / norm


class _VoiceprintService:
    def __init__(self):
        self._lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._extractor = None
        self._loaded_model_path: Optional[str] = None
        self._load_failed_path: Optional[str] = None
        self._load_time_ms: float = 0.0
        self._last_latency_ms: float = 0.0
        self._last_error: Optional[str] = None

        self._profiles_cache: dict[str, dict[str, Any]] = {}
        self._profiles_loaded_path: Optional[str] = None
        self._profiles_loaded_mtime: float = -1.0

        self._runtime_overrides: dict[str, Any] = {}
        self._last_checks: deque[dict[str, Any]] = deque(maxlen=15)
        self._total_verified: int = 0
        self._total_rejected: int = 0
        self._total_bypassed: int = 0
        self._enrollment_state: dict[str, Any] = {
            "active": False,
            "step": 0,
            "total": 0,
            "status": "idle",
            "last_message": "",
            "updated_at": 0.0,
        }

    def _get_config(self) -> dict[str, Any]:
        cfg = ConfigManager.instance().get_app_config("speaker_verification", {}) or {}
        if not isinstance(cfg, dict):
            cfg = {}
        merged = dict(cfg)
        merged.update(self._runtime_overrides)
        return merged

    def _get_profiles_path(self) -> Path:
        raw = str(self._get_config().get("profiles_path", "") or "").strip()
        if raw:
            return Path(os.path.expanduser(raw))
        return DEFAULT_PROFILES_PATH

    def is_enabled(self) -> bool:
        return bool(self._get_config().get("enabled", False))

    def get_default_speaker(self) -> str:
        return str(self._get_config().get("default_speaker", "owner") or "owner").strip() or "owner"

    def get_enroll_phrases(self) -> list[str]:
        cfg = self._get_config()
        phrases = cfg.get("enroll_phrases")
        if isinstance(phrases, (list, tuple)) and phrases:
            out = [str(p).strip() for p in phrases if str(p).strip()]
            if out:
                return out
        return list(DEFAULT_ENROLL_PHRASES)

    def get_enroll_samples_required(self) -> int:
        cfg = self._get_config()
        try:
            n = int(cfg.get("enroll_samples_required", 3))
        except Exception:
            n = 3
        return max(1, min(6, n))

    def set_enrollment_state(
        self,
        *,
        active: bool,
        step: int = 0,
        total: int = 0,
        status: str = "idle",
        last_message: str = "",
    ) -> None:
        self._enrollment_state = {
            "active": bool(active),
            "step": int(step),
            "total": int(total),
            "status": str(status),
            "last_message": str(last_message),
            "updated_at": round(time.time(), 1),
        }

    def match_enroll_keyword(self, text: str) -> Optional[str]:
        cfg = self._get_config()
        keywords = cfg.get("enroll_keywords")
        if not isinstance(keywords, (list, tuple)):
            keywords = DEFAULT_ENROLL_KEYWORDS
        cleaned = _normalize_vp_command(text)
        if not cleaned or len(cleaned) > 14:
            return None
        if any(q in cleaned for q in ("什么", "怎么", "为什么", "失败", "原理")):
            return None
        for kw in keywords:
            norm_kw = _normalize_vp_command(str(kw or ""))
            if not norm_kw:
                continue
            if cleaned == norm_kw or (norm_kw in cleaned and len(cleaned) <= len(norm_kw) + 6):
                return str(kw)
        return None

    def match_test_keyword(self, text: str) -> Optional[str]:
        cfg = self._get_config()
        keywords = cfg.get("test_keywords")
        if not isinstance(keywords, (list, tuple)):
            keywords = DEFAULT_TEST_KEYWORDS
        cleaned = _normalize_vp_command(text)
        if not cleaned or len(cleaned) > 14:
            return None
        if any(q in cleaned for q in ("什么", "怎么", "为什么", "原理")):
            return None
        for kw in keywords:
            norm_kw = _normalize_vp_command(str(kw or ""))
            if not norm_kw:
                continue
            if cleaned == norm_kw or (norm_kw in cleaned and len(cleaned) <= len(norm_kw) + 6):
                return str(kw)
        return None

    def match_reset_keyword(self, text: str) -> Optional[str]:
        cfg = self._get_config()
        keywords = cfg.get("reset_keywords")
        if not isinstance(keywords, (list, tuple)):
            keywords = DEFAULT_RESET_KEYWORDS
        cleaned = _normalize_vp_command(text)
        if not cleaned or len(cleaned) > 14:
            return None
        if any(q in cleaned for q in ("什么", "怎么", "为什么", "原理")):
            return None
        for kw in keywords:
            norm_kw = _normalize_vp_command(str(kw or ""))
            if not norm_kw:
                continue
            if cleaned == norm_kw or (norm_kw in cleaned and len(cleaned) <= len(norm_kw) + 6):
                return str(kw)
        return None

    def set_runtime_override(
        self,
        *,
        enabled: Optional[bool] = None,
        mode: Optional[str] = None,
        threshold: Optional[float] = None,
        min_duration_seconds: Optional[float] = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self._runtime_overrides["enabled"] = bool(enabled)
        if mode is not None:
            m = str(mode).strip().lower()
            if m not in ("filter", "observe"):
                raise ValueError("mode must be 'filter' or 'observe'")
            self._runtime_overrides["mode"] = m
        if threshold is not None:
            th = max(0.1, min(0.95, float(threshold)))
            self._runtime_overrides["threshold"] = round(th, 4)
        if min_duration_seconds is not None:
            md = max(0.2, min(5.0, float(min_duration_seconds)))
            self._runtime_overrides["min_duration_seconds"] = round(md, 3)
        if self.is_enabled():
            self.ensure_loaded()
        return self.get_status()

    def ensure_loaded(self) -> bool:
        cfg = self._get_config()
        if not bool(cfg.get("enabled", False)):
            return False

        model_path = _resolve_model_path(cfg.get("model", DEFAULT_SV_MODEL))
        model_path_str = str(model_path)

        with self._lock:
            if self._extractor is not None and self._loaded_model_path == model_path_str:
                return True
            if self._load_failed_path == model_path_str:
                return False

            if not model_path.exists():
                self._load_failed_path = model_path_str
                self._last_error = f"Speaker embedding model not found: {model_path_str}"
                logger.warning(f"[Voiceprint] ⚠️ {self._last_error}")
                return False

            try:
                import sherpa_onnx

                t0 = time.perf_counter()
                num_threads = max(1, int(cfg.get("num_threads", 2)))
                provider = str(cfg.get("provider", "cpu") or "cpu")
                sv_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=model_path_str,
                    num_threads=num_threads,
                    provider=provider,
                )
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(sv_cfg)
                self._loaded_model_path = model_path_str
                self._load_failed_path = None
                self._last_error = None
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                profiles = self._load_profiles()
                speakers = list(profiles.keys())
                logger.info(
                    f"🪪 Voiceprint: CAM++ 声纹识别模型已加载 "
                    f"(模型={model_path.name}, 维度={self._extractor.dim}, "
                    f"模式={cfg.get('mode', 'filter')}, 阈值={cfg.get('threshold', 0.48)}, "
                    f"已注册={speakers or '无'}, 耗时={self._load_time_ms}ms)",
                    module="Voiceprint",
                )
                return True
            except Exception as exc:
                self._load_failed_path = model_path_str
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.error(f"[Voiceprint] 加载声纹模型失败，已降级为放行: {self._last_error}")
                return False

    def _load_profiles(self) -> dict[str, dict[str, Any]]:
        path = self._get_profiles_path()
        path_str = str(path)

        with self._profile_lock:
            if not path.exists():
                self._profiles_cache = {}
                self._profiles_loaded_path = path_str
                self._profiles_loaded_mtime = -1.0
                return {}

            try:
                mtime = path.stat().st_mtime
            except OSError:
                return dict(self._profiles_cache)

            if self._profiles_loaded_path == path_str and self._profiles_loaded_mtime == mtime:
                return dict(self._profiles_cache)

            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                speakers_raw = raw.get("speakers", {}) if isinstance(raw, dict) else {}
                parsed: dict[str, dict[str, Any]] = {}
                for name, entry in speakers_raw.items():
                    if not isinstance(entry, dict):
                        continue
                    samples: list[np.ndarray] = []
                    for s in entry.get("samples", []) or []:
                        normed = _l2_normalize(np.asarray(s, dtype=np.float32))
                        if normed is not None:
                            samples.append(normed)
                    mean_vec = None
                    if entry.get("mean"):
                        mean_vec = _l2_normalize(np.asarray(entry["mean"], dtype=np.float32))
                    if mean_vec is None and samples:
                        mean_vec = _l2_normalize(np.mean(np.stack(samples, axis=0), axis=0))
                    if mean_vec is None:
                        continue
                    if not samples:
                        samples = [mean_vec]
                    parsed[str(name)] = {
                        "samples": samples,
                        "mean": mean_vec,
                        "sample_count": len(samples),
                        "updated_at": float(entry.get("updated_at", 0.0) or 0.0),
                        "avg_intra_sim": entry.get("avg_intra_sim"),
                    }
                self._profiles_cache = parsed
                self._profiles_loaded_path = path_str
                self._profiles_loaded_mtime = mtime
                return dict(parsed)
            except Exception as exc:
                self._last_error = f"Failed to load voiceprints: {exc}"
                logger.error(f"[Voiceprint] 读取声纹档案失败 ({path_str}): {exc}")
                return dict(self._profiles_cache)

    def _save_profiles(self, profiles: dict[str, dict[str, Any]]) -> None:
        path = self._get_profiles_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = self._get_config()
        payload = {
            "version": 1,
            "model": _resolve_model_path(cfg.get("model", DEFAULT_SV_MODEL)).name,
            "updated_at": time.time(),
            "speakers": {},
        }
        for name, entry in profiles.items():
            payload["speakers"][name] = {
                "samples": [np.asarray(v, dtype=np.float32).tolist() for v in entry["samples"]],
                "mean": np.asarray(entry["mean"], dtype=np.float32).tolist(),
                "sample_count": len(entry["samples"]),
                "updated_at": float(entry.get("updated_at", time.time())),
                "avg_intra_sim": entry.get("avg_intra_sim"),
            }

        tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        with self._profile_lock:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
            self._profiles_cache = dict(profiles)
            self._profiles_loaded_path = str(path)
            try:
                self._profiles_loaded_mtime = path.stat().st_mtime
            except OSError:
                self._profiles_loaded_mtime = -1.0

    def extract_embedding(
        self, pcm_bytes: bytes, sample_rate: int = 16000
    ) -> Optional[np.ndarray]:
        """Extract a unit L2-normalized speaker embedding from 16-bit mono PCM."""
        if not pcm_bytes:
            return None
        valid_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if valid_len < int(sample_rate * 2 * 0.2):  # at least 200ms
            return None

        # Force-load extractor even if enabled=False when explicitly enrolling
        if self._extractor is None:
            cfg = self._get_config()
            model_path = _resolve_model_path(cfg.get("model", DEFAULT_SV_MODEL))
            if model_path.exists():
                prev_override = self._runtime_overrides.get("enabled")
                try:
                    self._runtime_overrides["enabled"] = True
                    self.ensure_loaded()
                finally:
                    if prev_override is None:
                        self._runtime_overrides.pop("enabled", None)
                    else:
                        self._runtime_overrides["enabled"] = prev_override

        if self._extractor is None:
            return None

        try:
            samples = np.frombuffer(pcm_bytes[:valid_len], dtype=np.int16).astype(
                np.float32
            ) / 32768.0
            t0 = time.perf_counter()
            with self._lock:
                if self._extractor is None:
                    return None
                stream = self._extractor.create_stream()
                stream.accept_waveform(int(sample_rate), samples)
                stream.input_finished()
                if not self._extractor.is_ready(stream):
                    return None
                raw_emb = self._extractor.compute(stream)
            self._last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return _l2_normalize(np.asarray(raw_emb, dtype=np.float32))
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"[Voiceprint] 提取声纹向量失败: {self._last_error}")
            return None

    def enroll_samples(
        self,
        name: str,
        embeddings: list[np.ndarray],
        *,
        replace: bool = True,
    ) -> dict[str, Any]:
        speaker = str(name or self.get_default_speaker()).strip() or "owner"
        normed_new = []
        for e in embeddings:
            nv = _l2_normalize(e)
            if nv is not None:
                normed_new.append(nv)
        if not normed_new:
            raise ValueError("No valid speaker embeddings provided")

        profiles = self._load_profiles()
        if not replace and speaker in profiles:
            samples = list(profiles[speaker]["samples"]) + normed_new
        else:
            samples = list(normed_new)

        mean_vec = _l2_normalize(np.mean(np.stack(samples, axis=0), axis=0))
        if mean_vec is None:
            raise ValueError("Failed to compute mean speaker embedding")

        # Measure pairwise consistency across enrolled samples
        avg_intra: Optional[float] = None
        if len(samples) >= 2:
            sims = []
            for i in range(len(samples)):
                for j in range(i + 1, len(samples)):
                    sims.append(float(np.dot(samples[i], samples[j])))
            avg_intra = round(sum(sims) / len(sims), 4)

        profiles[speaker] = {
            "samples": samples,
            "mean": mean_vec,
            "sample_count": len(samples),
            "updated_at": time.time(),
            "avg_intra_sim": avg_intra,
        }
        self._save_profiles(profiles)
        logger.info(
            f"🪪 声纹已保存: speaker={speaker}, samples={len(samples)}, "
            f"avg_intra_sim={avg_intra}, path={self._get_profiles_path()}",
            module="Voiceprint",
        )
        return {
            "speaker": speaker,
            "sample_count": len(samples),
            "avg_intra_sim": avg_intra,
            "profiles_path": str(self._get_profiles_path()),
        }

    def remove_speaker(self, name: str) -> bool:
        profiles = self._load_profiles()
        if name not in profiles:
            return False
        profiles.pop(name, None)
        self._save_profiles(profiles)
        logger.info(f"🪪 已删除声纹: speaker={name}", module="Voiceprint")
        return True

    def reset_all(self) -> int:
        profiles = self._load_profiles()
        count = len(profiles)
        self._save_profiles({})
        logger.info(f"🪪 已清空全部声纹 ({count} 个)", module="Voiceprint")
        return count

    def verify(self, pcm_bytes: bytes, sample_rate: int = 16000) -> dict[str, Any]:
        """Verify whether pcm_bytes matches any enrolled speaker."""
        cfg = self._get_config()
        duration_s = round(len(pcm_bytes) / max(1, sample_rate * 2), 2)
        threshold = float(cfg.get("threshold", 0.48))
        min_dur = float(cfg.get("min_duration_seconds", 0.8))
        mode = str(cfg.get("mode", "filter") or "filter").strip().lower()
        if mode not in ("filter", "observe"):
            mode = "filter"
        allow_unregistered = bool(cfg.get("allow_unregistered", True))

        def _record(res: dict[str, Any]) -> dict[str, Any]:
            self._last_checks.append(
                {
                    "ts": round(time.time(), 1),
                    "duration_s": res["duration_s"],
                    "allowed": res["allowed"],
                    "matched": res["matched"],
                    "speaker": res["speaker"],
                    "score": res["score"],
                    "threshold": res["threshold"],
                    "mode": res["mode"],
                    "reason": res["reason"],
                }
            )
            return res

        if not bool(cfg.get("enabled", False)):
            self._total_bypassed += 1
            return {
                "allowed": True,
                "matched": False,
                "speaker": None,
                "score": None,
                "mean_score": None,
                "max_sample_score": None,
                "threshold": threshold,
                "mode": mode,
                "reason": "disabled",
                "duration_s": duration_s,
            }

        profiles = self._load_profiles()
        if not profiles:
            self._total_bypassed += 1
            return _record(
                {
                    "allowed": allow_unregistered,
                    "matched": False,
                    "speaker": None,
                    "score": None,
                    "mean_score": None,
                    "max_sample_score": None,
                    "threshold": threshold,
                    "mode": mode,
                    "reason": "no_enrolled_speakers",
                    "duration_s": duration_s,
                }
            )

        if duration_s < min_dur:
            self._total_bypassed += 1
            return _record(
                {
                    "allowed": True,
                    "matched": False,
                    "speaker": None,
                    "score": None,
                    "mean_score": None,
                    "max_sample_score": None,
                    "threshold": threshold,
                    "mode": mode,
                    "reason": "too_short_bypass",
                    "duration_s": duration_s,
                }
            )

        emb = self.extract_embedding(pcm_bytes, sample_rate=sample_rate)
        if emb is None:
            self._total_bypassed += 1
            return _record(
                {
                    "allowed": True,
                    "matched": False,
                    "speaker": None,
                    "score": None,
                    "mean_score": None,
                    "max_sample_score": None,
                    "threshold": threshold,
                    "mode": mode,
                    "reason": "extractor_unavailable",
                    "duration_s": duration_s,
                }
            )

        best_speaker: Optional[str] = None
        best_score: float = -1.0
        best_mean: float = -1.0
        best_max_sample: float = -1.0

        for name, entry in profiles.items():
            mean_sim = float(np.dot(emb, entry["mean"]))
            sample_sims = [float(np.dot(emb, s)) for s in entry["samples"]]
            max_sim = max(sample_sims) if sample_sims else mean_sim
            combined = 0.6 * mean_sim + 0.4 * max_sim
            if combined > best_score:
                best_score = combined
                best_mean = mean_sim
                best_max_sample = max_sim
                best_speaker = name

        matched = best_score >= threshold
        if mode == "observe":
            allowed = True
            reason = "observe_match" if matched else "observe_reject"
            self._total_verified += 1
        else:
            allowed = matched
            if matched:
                reason = "verified"
                self._total_verified += 1
            else:
                reason = "rejected_non_owner"
                self._total_rejected += 1

        return _record(
            {
                "allowed": allowed,
                "matched": matched,
                "speaker": best_speaker,
                "score": round(best_score, 4),
                "mean_score": round(best_mean, 4),
                "max_sample_score": round(best_max_sample, 4),
                "threshold": threshold,
                "mode": mode,
                "reason": reason,
                "duration_s": duration_s,
            }
        )

    def get_status(self) -> dict[str, Any]:
        cfg = self._get_config()
        model_path = _resolve_model_path(cfg.get("model", DEFAULT_SV_MODEL))
        profiles = self._load_profiles()
        enrolled = {
            name: {
                "sample_count": entry["sample_count"],
                "updated_at": entry["updated_at"],
                "avg_intra_sim": entry.get("avg_intra_sim"),
            }
            for name, entry in profiles.items()
        }
        return {
            "enabled": bool(cfg.get("enabled", False)),
            "loaded": self._extractor is not None,
            "model": model_path.name,
            "model_path": str(model_path),
            "model_exists": model_path.exists(),
            "profiles_path": str(self._get_profiles_path()),
            "enrolled_speakers": enrolled,
            "has_enrolled": bool(enrolled),
            "mode": str(cfg.get("mode", "filter") or "filter"),
            "threshold": float(cfg.get("threshold", 0.48)),
            "min_duration_seconds": float(cfg.get("min_duration_seconds", 0.8)),
            "allow_unregistered": bool(cfg.get("allow_unregistered", True)),
            "enroll_samples_required": self.get_enroll_samples_required(),
            "enroll_keywords": list(cfg.get("enroll_keywords") or DEFAULT_ENROLL_KEYWORDS),
            "test_keywords": list(cfg.get("test_keywords") or DEFAULT_TEST_KEYWORDS),
            "reset_keywords": list(cfg.get("reset_keywords") or DEFAULT_RESET_KEYWORDS),
            "enrollment": dict(self._enrollment_state),
            "load_time_ms": self._load_time_ms,
            "last_latency_ms": self._last_latency_ms,
            "stats": {
                "verified": self._total_verified,
                "rejected": self._total_rejected,
                "bypassed": self._total_bypassed,
            },
            "last_checks": list(self._last_checks),
            "last_error": self._last_error,
        }


VoiceprintService = _VoiceprintService()
