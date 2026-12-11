r"""Declarative Harness Router for native XiaoAI ASR utterances.

Routes recognized text from XiaoAI's native pipeline (hardware beamforming, AEC,
and Xiaomi cloud ASR) to configured backends (e.g. Claude, OpenClaw, OpenAI,
QwenPaw, XiaoZhi) without hardcoding wake words or assistant names in engine code.

Configuration lives in APP_CONFIG["harness"]:
    "harness": {
        "enabled": True,
        "aliases": {"friday": ["星期五", "friday", "弗莱迪", ...]},
        "rules": [
            {
                "name": "enter_chat",
                "priority": 100,
                "match": {"exact": ["{friday}", "召唤{friday}"]},
                "backend": "claude",
                "action": "enter_conversation",
                "ack_text": "我在",
            },
            {
                "name": "dispatch_and_chat",
                "priority": 80,
                "match": {
                    "prefixes": ["让{friday}", "问{friday}"],
                    "regex": [r"^(?:{friday})[\s，,：:]+(?P<payload>.+)$"],
                },
                "exclude_regex": [r"^星期五[的是有几去]"],
                "strip_prefix": True,
                "min_payload_chars": 1,
                "empty_payload_action": "enter_conversation",
                "empty_ack_text": "我在",
                "backend": "claude",
                "action": "dispatch_and_chat",
                "ack_sound": False,
            },
        ],
        "fallback_to_before_wakeup": True,
    }
"""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from core.utils.config import ConfigManager
from core.utils.logger import logger

_EDGE_PUNCT_RE = re.compile(r'^[\s，。！？、,.!?~～：:；;“”"\'（）()【】\[\]]+|[\s，。！？、,.!?~～：:；;“”"\'（）()【】\[\]]+$')
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_WHITESPACE_RE = re.compile(r"\s+")

VALID_ACTIONS = frozenset(
    {
        "enter_conversation",
        "dispatch_and_chat",
        "single_turn",
        "fire_and_forget",
        "passthrough",
    }
)


@dataclass(frozen=True)
class RouteDecision:
    matched: bool
    rule_name: str = ""
    backend: str = ""
    action: str = "passthrough"
    raw_text: str = ""
    payload: str = ""
    matched_trigger: str = ""
    ack_text: str = ""
    ack_sound: bool = False
    session_key: str = ""
    downgraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_edge_punct(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return _EDGE_PUNCT_RE.sub("", text.strip())


def _normalize_exact(text: str) -> str:
    cleaned = _strip_edge_punct(text)
    cleaned = re.sub(r"[\s，。！？、,.!?~～：:；;]+", "", cleaned)
    return cleaned.lower()


def _is_ascii_alnum(ch: str) -> bool:
    return bool(ch) and ord(ch) < 128 and ch.isalnum()


def _expand_templates(
    templates: list[str],
    aliases: dict[str, list[str]],
) -> list[str]:
    """Expand `{alias}` placeholders in exact/prefix templates."""
    expanded: list[str] = []
    seen: set[str] = set()

    for raw in templates or []:
        tpl = str(raw or "").strip()
        if not tpl:
            continue
        names = list(dict.fromkeys(_PLACEHOLDER_RE.findall(tpl)))
        if not names:
            key = tpl.lower()
            if key not in seen:
                seen.add(key)
                expanded.append(tpl)
            continue

        value_lists: list[list[str]] = []
        valid = True
        for name in names:
            vals = aliases.get(name) or []
            if not vals:
                valid = False
                break
            value_lists.append(vals)
        if not valid:
            continue

        for combo in itertools.product(*value_lists):
            candidate = tpl
            for name, val in zip(names, combo):
                candidate = candidate.replace(f"{{{name}}}", val)
            candidate = candidate.strip()
            key = candidate.lower()
            if candidate and key not in seen:
                seen.add(key)
                expanded.append(candidate)

    return expanded


def _expand_regex_aliases(pattern: str, aliases: dict[str, list[str]]) -> str:
    """Replace `{alias}` in a regex pattern with an alternation `(?:a|b|...)`."""

    def _replace(match: re.Match) -> str:
        name = match.group(1)
        vals = aliases.get(name)
        if not vals:
            return match.group(0)
        ordered = sorted(
            (str(v).strip() for v in vals if str(v).strip()),
            key=len,
            reverse=True,
        )
        if not ordered:
            return match.group(0)
        return "(?:" + "|".join(re.escape(v) for v in ordered) + ")"

    return _PLACEHOLDER_RE.sub(_replace, pattern)


def _match_prefix_preserving_case(text: str, prefix: str) -> tuple[bool, str]:
    """Case-insensitive prefix match with ASCII word-boundary protection.

    Allows flexible whitespace inside the prefix (e.g. `让 friday` matches `让Friday`
    or `让 Friday`) and returns `(matched, remaining_text_preserving_case)`.
    """
    if not text or not prefix:
        return False, ""

    # Build a small regex that allows optional spaces between tokens in prefix
    parts = [re.escape(p) for p in prefix.strip().split() if p]
    if not parts:
        return False, ""
    joined = r"[\s，,、]*".join(parts)

    # Also allow optional space between adjacent Chinese and ASCII runs (e.g. `让friday` matching `让 Friday`)
    if len(parts) == 1:
        raw_p = prefix.strip()
        segs = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", raw_p)
        if len(segs) > 1:
            joined = r"\s*".join(re.escape(s) for s in segs)

    m = re.match(rf"^(?:{joined})", text, flags=re.IGNORECASE)
    if not m:
        return False, ""

    end = m.end()
    # Prevent cutting through the middle of an ASCII word (e.g. `claude` in `claudette`)
    if end > 0 and end < len(text):
        last_ch = text[end - 1]
        next_ch = text[end]
        if _is_ascii_alnum(last_ch) and _is_ascii_alnum(next_ch):
            return False, ""

    remainder = text[end:]
    return True, remainder


@dataclass
class _CompiledRule:
    name: str
    priority: int
    order: int
    backend: str
    action: str
    strip_prefix: bool
    min_payload_chars: int
    empty_payload_action: str
    empty_ack_text: str
    ack_text: str
    ack_sound: bool
    session_key: str
    exact_map: dict[str, str]  # normalized -> canonical template
    prefixes: list[str]  # sorted longest-first
    regexes: list[re.Pattern]
    exclude_regexes: list[re.Pattern]


class HarnessRouter:
    """Singleton config-driven utterance router for native XiaoAI ASR."""

    LOG_MODULE = "Harness"

    _enabled: bool = False
    _fallback_to_before_wakeup: bool = True
    _sticky_window_seconds: float = 0.0
    _aliases: dict[str, list[str]] = {}
    _global_exclude_regexes: list[re.Pattern] = []
    _rules: list[_CompiledRule] = []
    _loaded: bool = False

    # Runtime observability
    _total_evaluated: int = 0
    _total_matched: int = 0
    _total_passthrough: int = 0
    _by_rule: dict[str, int] = {}
    _last_decision: dict[str, Any] | None = None
    _last_evaluated_at: float = 0.0

    @classmethod
    def refresh_from_config(cls, config: dict[str, Any] | None = None) -> None:
        if config is None:
            config = ConfigManager.instance().get_app_config("harness", {}) or {}
        if not isinstance(config, dict) or not config:
            cls._enabled = False
            cls._fallback_to_before_wakeup = True
            cls._sticky_window_seconds = 0.0
            cls._aliases = {}
            cls._global_exclude_regexes = []
            cls._rules = []
            cls._loaded = True
            return

        cls._enabled = bool(config.get("enabled", True))
        cls._fallback_to_before_wakeup = bool(
            config.get("fallback_to_before_wakeup", True)
        )
        try:
            cls._sticky_window_seconds = max(
                0.0, float(config.get("sticky_window_seconds", 0.0) or 0.0)
            )
        except (TypeError, ValueError):
            cls._sticky_window_seconds = 0.0

        raw_aliases = config.get("aliases", {}) or {}
        aliases: dict[str, list[str]] = {}
        if isinstance(raw_aliases, dict):
            for key, vals in raw_aliases.items():
                if not isinstance(key, str):
                    continue
                if isinstance(vals, (list, tuple, set)):
                    cleaned_vals = [
                        str(v).strip() for v in vals if isinstance(v, str) and v.strip()
                    ]
                elif isinstance(vals, str) and vals.strip():
                    cleaned_vals = [vals.strip()]
                else:
                    cleaned_vals = []
                if cleaned_vals:
                    aliases[key.strip()] = cleaned_vals
        cls._aliases = aliases

        cls._global_exclude_regexes = cls._compile_regex_list(
            config.get("exclude_regex", []) or [],
            aliases,
            label="global.exclude_regex",
        )

        compiled_rules: list[_CompiledRule] = []
        raw_rules = config.get("rules", []) or []
        if isinstance(raw_rules, list):
            for idx, item in enumerate(raw_rules):
                if not isinstance(item, dict):
                    continue
                if item.get("enabled", True) is False:
                    continue
                rule = cls._compile_rule(item, idx, aliases)
                if rule is not None:
                    compiled_rules.append(rule)

        compiled_rules.sort(key=lambda r: (-r.priority, r.order))
        cls._rules = compiled_rules
        cls._loaded = True

        logger.info(
            f"🧭 HarnessRouter loaded: enabled={cls._enabled}, "
            f"rules={len(cls._rules)}, aliases={list(cls._aliases.keys())}",
            module=cls.LOG_MODULE,
        )

    @classmethod
    def _compile_regex_list(
        cls,
        patterns: list[Any],
        aliases: dict[str, list[str]],
        *,
        label: str,
    ) -> list[re.Pattern]:
        out: list[re.Pattern] = []
        for raw in patterns or []:
            if not isinstance(raw, str) or not raw.strip():
                continue
            expanded = _expand_regex_aliases(raw.strip(), aliases)
            try:
                out.append(re.compile(expanded, flags=re.IGNORECASE))
            except re.error as exc:
                logger.warning(
                    f"Invalid regex in {label}: {raw!r} -> {exc}",
                    module=cls.LOG_MODULE,
                )
        return out

    @classmethod
    def _compile_rule(
        cls,
        item: dict[str, Any],
        order: int,
        aliases: dict[str, list[str]],
    ) -> _CompiledRule | None:
        name = str(item.get("name") or f"rule_{order}").strip()
        backend = str(item.get("backend") or "claude").strip().lower()
        action = str(item.get("action") or "dispatch_and_chat").strip().lower()
        if action not in VALID_ACTIONS:
            logger.warning(
                f"Skipping rule {name!r}: invalid action={action!r}",
                module=cls.LOG_MODULE,
            )
            return None

        try:
            priority = int(item.get("priority", 0))
        except (TypeError, ValueError):
            priority = 0

        match_cfg = item.get("match") or {}
        if not isinstance(match_cfg, dict):
            match_cfg = {}

        exact_expanded = _expand_templates(match_cfg.get("exact") or [], aliases)
        exact_map: dict[str, str] = {}
        for ex in exact_expanded:
            norm = _normalize_exact(ex)
            if norm and norm not in exact_map:
                exact_map[norm] = ex

        prefixes_expanded = _expand_templates(match_cfg.get("prefixes") or [], aliases)
        prefixes_sorted = sorted(prefixes_expanded, key=len, reverse=True)

        regexes = cls._compile_regex_list(
            match_cfg.get("regex") or [],
            aliases,
            label=f"rule.{name}.regex",
        )
        exclude_regexes = cls._compile_regex_list(
            item.get("exclude_regex") or [],
            aliases,
            label=f"rule.{name}.exclude_regex",
        )

        if not (exact_map or prefixes_sorted or regexes):
            logger.warning(
                f"Skipping rule {name!r}: empty match specification",
                module=cls.LOG_MODULE,
            )
            return None

        try:
            min_payload = max(0, int(item.get("min_payload_chars", 1)))
        except (TypeError, ValueError):
            min_payload = 1

        empty_action = str(
            item.get("empty_payload_action", "enter_conversation") or "enter_conversation"
        ).strip().lower()
        if empty_action not in VALID_ACTIONS:
            empty_action = "enter_conversation"

        return _CompiledRule(
            name=name,
            priority=priority,
            order=order,
            backend=backend,
            action=action,
            strip_prefix=bool(item.get("strip_prefix", True)),
            min_payload_chars=min_payload,
            empty_payload_action=empty_action,
            empty_ack_text=str(item.get("empty_ack_text", "我在") or ""),
            ack_text=str(item.get("ack_text", "") or ""),
            ack_sound=bool(item.get("ack_sound", False)),
            session_key=str(item.get("session_key", "") or "").strip(),
            exact_map=exact_map,
            prefixes=prefixes_sorted,
            regexes=regexes,
            exclude_regexes=exclude_regexes,
        )

    @classmethod
    def ensure_loaded(cls) -> None:
        if not cls._loaded:
            cls.refresh_from_config()

    @classmethod
    def is_enabled(cls) -> bool:
        cls.ensure_loaded()
        return cls._enabled

    @classmethod
    def fallback_to_before_wakeup(cls) -> bool:
        cls.ensure_loaded()
        return cls._fallback_to_before_wakeup

    @classmethod
    def match(cls, text: str, *, record_stats: bool = True) -> RouteDecision:
        """Evaluate a recognized utterance against Harness rules."""
        cls.ensure_loaded()
        raw_text = str(text or "").strip()
        if not cls._enabled or not raw_text:
            return RouteDecision(matched=False, action="passthrough", raw_text=raw_text)

        cleaned = _strip_edge_punct(raw_text)
        norm_exact = _normalize_exact(raw_text)
        if not cleaned:
            return RouteDecision(matched=False, action="passthrough", raw_text=raw_text)

        # Global veto patterns
        for pat in cls._global_exclude_regexes:
            if pat.search(cleaned):
                decision = RouteDecision(
                    matched=False, action="passthrough", raw_text=raw_text
                )
                if record_stats:
                    cls._record(decision)
                return decision

        for rule in cls._rules:
            if any(pat.search(cleaned) for pat in rule.exclude_regexes):
                continue

            matched_trigger = ""
            payload = ""
            is_hit = False

            # 1. Exact match
            if norm_exact in rule.exact_map:
                is_hit = True
                matched_trigger = rule.exact_map[norm_exact]
                payload = ""

            # 2. Prefix match (longest-first)
            if not is_hit and rule.prefixes:
                for prefix in rule.prefixes:
                    ok, remainder = _match_prefix_preserving_case(cleaned, prefix)
                    if ok:
                        is_hit = True
                        matched_trigger = prefix
                        payload = (
                            _strip_edge_punct(remainder)
                            if rule.strip_prefix
                            else cleaned
                        )
                        break

            # 3. Regex match (supports optional named `(?P<payload>...)` group)
            if not is_hit and rule.regexes:
                for pat in rule.regexes:
                    m = pat.search(cleaned)
                    if m:
                        is_hit = True
                        matched_trigger = m.group(0)
                        groupdict = m.groupdict()
                        if "payload" in groupdict and groupdict["payload"] is not None:
                            payload = _strip_edge_punct(groupdict["payload"])
                        elif rule.strip_prefix:
                            rest = (cleaned[: m.start()] + " " + cleaned[m.end() :]).strip()
                            payload = _strip_edge_punct(_WHITESPACE_RE.sub(" ", rest))
                        else:
                            payload = cleaned
                        break

            if not is_hit:
                continue

            action = rule.action
            ack_text = rule.ack_text
            downgraded = False

            if action in ("dispatch_and_chat", "single_turn", "fire_and_forget"):
                if len(payload) < rule.min_payload_chars:
                    if rule.empty_payload_action == "passthrough":
                        continue
                    action = rule.empty_payload_action
                    ack_text = rule.empty_ack_text or ack_text
                    payload = ""
                    downgraded = True

            decision = RouteDecision(
                matched=(action != "passthrough"),
                rule_name=rule.name,
                backend=rule.backend,
                action=action,
                raw_text=raw_text,
                payload=payload,
                matched_trigger=matched_trigger,
                ack_text=ack_text,
                ack_sound=rule.ack_sound,
                session_key=rule.session_key,
                downgraded=downgraded,
            )
            if record_stats:
                cls._record(decision)
            return decision

        decision = RouteDecision(matched=False, action="passthrough", raw_text=raw_text)
        if record_stats:
            cls._record(decision)
        return decision

    @classmethod
    def _record(cls, decision: RouteDecision) -> None:
        cls._total_evaluated += 1
        cls._last_evaluated_at = time.time()
        cls._last_decision = decision.to_dict()
        if decision.matched:
            cls._total_matched += 1
            cls._by_rule[decision.rule_name] = cls._by_rule.get(decision.rule_name, 0) + 1
        else:
            cls._total_passthrough += 1

    @classmethod
    def get_status(cls) -> dict[str, Any]:
        cls.ensure_loaded()
        return {
            "enabled": cls._enabled,
            "fallback_to_before_wakeup": cls._fallback_to_before_wakeup,
            "sticky_window_seconds": cls._sticky_window_seconds,
            "aliases": cls._aliases,
            "rules": [
                {
                    "name": r.name,
                    "priority": r.priority,
                    "backend": r.backend,
                    "action": r.action,
                    "exact_count": len(r.exact_map),
                    "prefix_count": len(r.prefixes),
                    "regex_count": len(r.regexes),
                    "exclude_count": len(r.exclude_regexes),
                }
                for r in cls._rules
            ],
            "stats": {
                "total_evaluated": cls._total_evaluated,
                "total_matched": cls._total_matched,
                "total_passthrough": cls._total_passthrough,
                "by_rule": dict(cls._by_rule),
                "last_evaluated_at": cls._last_evaluated_at,
                "last_decision": cls._last_decision,
            },
        }
