from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from cot_proxy.config import Settings

DEFAULT_VARIANTS = [
    {"id": "off", "settings": {"reasoningEffort": "off"}},
    {"id": "low", "settings": {"reasoningEffort": "low"}},
    {"id": "medium", "settings": {"reasoningEffort": "medium"}},
    {"id": "high", "settings": {"reasoningEffort": "high"}},
    {"id": "xhigh", "settings": {"reasoningEffort": "xhigh"}},
    {"id": "max", "settings": {"reasoningEffort": "max"}},
]

DEFAULT_THINKING_MODELS = [
    "deepseek-v4.1-flash",
    "glm-5.4",
    "kimi-k3.2-flash",
    "minimax-m4",
]


def mask_api_key(key: str) -> str:
    val = (key or "").strip()
    if not val:
        return "(empty)"
    if val.lower() in ("from-claude-settings", "inherit", "passthrough"):
        return val
    if len(val) <= 10:
        return val[:2] + "****"
    return f"{val[:6]}...{val[-4:]}"


def resolve_api_key_value(configured: str) -> str | None:
    val = (configured or "").strip()
    if not val or val.lower() == "passthrough":
        return None
    if val.lower() == "from-claude-settings":
        settings_path = Path.home() / ".claude" / "settings.json"
        if not settings_path.exists():
            return None
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
            env = data.get("env") or {}
            token = env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY") or ""
            return str(token).strip() or None
        except Exception:
            return None
    return val


@dataclass
class OpenCodeProfile:
    name: str
    api_key: str = "from-claude-settings"
    openai_base_url: str = "https://opencode.ai/inference/go/openai"
    anthropic_base_url: str = "https://opencode.ai/inference/go/anthropic"
    session_id: str = "ses_cot_proxy_local"

    def masked_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "api_key_masked": mask_api_key(self.api_key),
            "api_key_source": (
                "claude-settings"
                if self.api_key.strip().lower() == "from-claude-settings"
                else "custom"
            ),
            "openai_base_url": self.openai_base_url,
            "anthropic_base_url": self.anthropic_base_url,
            "session_id": self.session_id,
        }


@dataclass
class RuntimeMetrics:
    started_at: float = field(default_factory=time.time)
    active_streams: int = 0
    total_requests: int = 0
    total_summarized_requests: int = 0
    total_raw_chars: int = 0
    total_summary_chars: int = 0
    last_model: str = ""
    last_profile: str = ""
    last_request_at: float | None = None
    last_error: str | None = None


class RuntimeStore:
    """Hot-reloadable runtime config & OpenCode key profile store backed by JSON."""

    def __init__(self, settings: Settings, state_path: Path | None = None) -> None:
        self.settings = settings
        self.state_path = state_path or settings.state_file
        self.metrics = RuntimeMetrics()

        self.profiles: dict[str, OpenCodeProfile] = {
            "default": OpenCodeProfile(
                name="default",
                api_key=settings.upstream_api_key,
                openai_base_url=settings.upstream_openai_url,
                anthropic_base_url=settings.upstream_anthropic_url,
                session_id=settings.default_opencode_session,
            )
        }
        self.active_profile_name: str = "default"

        # Active thinking model preferences (also syncable to opencode.jsonc)
        self.thinking_model: str = "deepseek-v4.1-flash"
        self.thinking_model_override: bool = False
        self.reasoning_effort_override: str = "auto"

        # Hot-mutable summarizer & chunker preferences
        self.summarizer_mode: Literal["llm", "passthrough", "mock"] = settings.summarizer_mode
        self.summarizer_base_url: str = settings.summarizer_base_url
        self.summarizer_api_key: str = settings.summarizer_api_key
        self.summarizer_model: str = settings.summarizer_model
        self.summarizer_disable_thinking: bool = settings.summarizer_disable_thinking
        self.summarizer_reasoning_effort: str = settings.summarizer_reasoning_effort
        self.summary_style: Literal["zh_hybrid", "zh_wozai", "zh_outline", "en_im"] = settings.summary_style
        self.chunk_min_chars: int = settings.chunk_min_chars
        self.chunk_soft_chars: int = settings.chunk_soft_chars
        self.chunk_hard_chars: int = settings.chunk_hard_chars
        self.final_flush_timeout_sec: float = settings.final_flush_timeout_sec

        self._load_persisted()

    def active_profile(self) -> OpenCodeProfile:
        if self.active_profile_name in self.profiles:
            return self.profiles[self.active_profile_name]
        first = next(iter(self.profiles.values()))
        self.active_profile_name = first.name
        return first

    def sync_into_settings(self) -> None:
        """Keep `self.settings` synchronized with live mutable fields."""
        prof = self.active_profile()
        self.settings.upstream_openai_url = prof.openai_base_url
        self.settings.upstream_anthropic_url = prof.anthropic_base_url
        self.settings.upstream_api_key = prof.api_key
        self.settings.default_opencode_session = prof.session_id
        self.settings.summarizer_mode = self.summarizer_mode
        self.settings.summarizer_base_url = self.summarizer_base_url
        self.settings.summarizer_api_key = self.summarizer_api_key
        self.settings.summarizer_model = self.summarizer_model
        self.settings.summarizer_disable_thinking = self.summarizer_disable_thinking
        self.settings.summarizer_reasoning_effort = self.summarizer_reasoning_effort
        self.settings.summary_style = self.summary_style
        self.settings.chunk_min_chars = self.chunk_min_chars
        self.settings.chunk_soft_chars = self.chunk_soft_chars
        self.settings.chunk_hard_chars = self.chunk_hard_chars
        self.settings.final_flush_timeout_sec = self.final_flush_timeout_sec

    def _load_persisted(self) -> None:
        if not self.state_path or not self.state_path.exists():
            self.sync_into_settings()
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            self.sync_into_settings()
            return

        profs = raw.get("profiles")
        if isinstance(profs, list) and profs:
            loaded: dict[str, OpenCodeProfile] = {}
            for item in profs:
                if isinstance(item, dict) and item.get("name"):
                    p = OpenCodeProfile(
                        name=str(item["name"]),
                        api_key=str(item.get("api_key", "from-claude-settings")),
                        openai_base_url=str(item.get("openai_base_url", self.settings.upstream_openai_url)),
                        anthropic_base_url=str(item.get("anthropic_base_url", self.settings.upstream_anthropic_url)),
                        session_id=str(item.get("session_id", self.settings.default_opencode_session)),
                    )
                    loaded[p.name] = p
            if loaded:
                self.profiles = loaded

        if raw.get("active_profile") in self.profiles:
            self.active_profile_name = str(raw["active_profile"])

        for attr in (
            "thinking_model",
            "thinking_model_override",
            "reasoning_effort_override",
            "summarizer_mode",
            "summarizer_base_url",
            "summarizer_api_key",
            "summarizer_model",
            "summarizer_disable_thinking",
            "summarizer_reasoning_effort",
            "summary_style",
            "chunk_min_chars",
            "chunk_soft_chars",
            "chunk_hard_chars",
            "final_flush_timeout_sec",
        ):
            if attr in raw and raw[attr] is not None:
                setattr(self, attr, raw[attr])

        self.sync_into_settings()

    def save(self) -> None:
        self.sync_into_settings()
        if not self.state_path:
            return
        payload = {
            "active_profile": self.active_profile_name,
            "profiles": [asdict(p) for p in self.profiles.values()],
            "thinking_model": self.thinking_model,
            "thinking_model_override": self.thinking_model_override,
            "reasoning_effort_override": self.reasoning_effort_override,
            "summarizer_mode": self.summarizer_mode,
            "summarizer_base_url": self.summarizer_base_url,
            "summarizer_api_key": self.summarizer_api_key,
            "summarizer_model": self.summarizer_model,
            "summarizer_disable_thinking": self.summarizer_disable_thinking,
            "summarizer_reasoning_effort": self.summarizer_reasoning_effort,
            "summary_style": self.summary_style,
            "chunk_min_chars": self.chunk_min_chars,
            "chunk_soft_chars": self.chunk_soft_chars,
            "chunk_hard_chars": self.chunk_hard_chars,
            "final_flush_timeout_sec": self.final_flush_timeout_sec,
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert_profile(self, profile: OpenCodeProfile, *, activate: bool = False) -> None:
        existing = self.profiles.get(profile.name)
        if existing and not profile.api_key.strip():
            # Preserve existing API key if user edited URL/session without re-entering key.
            profile.api_key = existing.api_key
        self.profiles[profile.name] = profile
        if activate:
            self.active_profile_name = profile.name
        self.save()

    def delete_profile(self, name: str) -> bool:
        if name not in self.profiles or len(self.profiles) <= 1:
            return False
        del self.profiles[name]
        if self.active_profile_name == name:
            self.active_profile_name = next(iter(self.profiles.keys()))
        self.save()
        return True

    def activate_profile(self, name: str) -> bool:
        if name not in self.profiles:
            return False
        self.active_profile_name = name
        self.save()
        return True

    def update_config(self, updates: dict[str, Any]) -> None:
        allowed_str = {
            "thinking_model",
            "reasoning_effort_override",
            "summarizer_mode",
            "summarizer_base_url",
            "summarizer_api_key",
            "summarizer_model",
            "summarizer_reasoning_effort",
            "summary_style",
        }
        allowed_bool = {"thinking_model_override", "summarizer_disable_thinking"}
        allowed_int = {"chunk_min_chars", "chunk_soft_chars", "chunk_hard_chars"}
        allowed_float = {"final_flush_timeout_sec"}

        for k, v in updates.items():
            if v is None:
                continue
            if k in allowed_str:
                if k == "summarizer_mode" and v not in ("llm", "passthrough", "mock"):
                    continue
                if k == "summary_style" and v not in ("zh_hybrid", "zh_wozai", "zh_outline", "en_im"):
                    continue
                setattr(self, k, str(v))
            elif k in allowed_bool:
                setattr(self, k, bool(v))
            elif k in allowed_int:
                setattr(self, k, max(40, int(v)))
            elif k in allowed_float:
                setattr(self, k, max(0.2, float(v)))
        self.save()

    def snapshot_config(self) -> dict[str, Any]:
        prof = self.active_profile()
        return {
            "active_profile": self.active_profile_name,
            "active_profile_detail": prof.masked_dict(),
            "profiles": [p.masked_dict() for p in self.profiles.values()],
            "thinking_model": self.thinking_model,
            "thinking_model_override": self.thinking_model_override,
            "reasoning_effort_override": self.reasoning_effort_override,
            "summarizer_mode": self.summarizer_mode,
            "summarizer_base_url": self.summarizer_base_url,
            "summarizer_api_key_masked": mask_api_key(self.summarizer_api_key),
            "summarizer_model": self.summarizer_model,
            "summarizer_disable_thinking": self.summarizer_disable_thinking,
            "summarizer_reasoning_effort": self.summarizer_reasoning_effort,
            "summary_style": self.summary_style,
            "chunk_min_chars": self.chunk_min_chars,
            "chunk_soft_chars": self.chunk_soft_chars,
            "chunk_hard_chars": self.chunk_hard_chars,
            "final_flush_timeout_sec": self.final_flush_timeout_sec,
        }


def sync_opencode_provider(
    *,
    models: list[str],
    proxy_host: str = "127.0.0.1",
    proxy_port: int = 18765,
    opencode_config_path: Path | None = None,
) -> dict[str, Any]:
    """Sync selected thinking models (with full reasoningEffort variants) into opencode.jsonc."""
    cfg_path = opencode_config_path or (Path.home() / ".config" / "opencode" / "opencode.jsonc")
    if not cfg_path.exists():
        raise FileNotFoundError(f"OpenCode config not found: {cfg_path}")

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    providers = data.setdefault("providers", {})

    model_entries: dict[str, Any] = {}
    unique_models = []
    for m in models:
        mid = m.strip()
        if mid and mid not in unique_models:
            unique_models.append(mid)
    if not unique_models:
        unique_models = ["deepseek-v4.1-flash"]

    for mid in unique_models:
        model_entries[mid] = {
            "name": f"{mid} (Live Summary)",
            "capabilities": {
                "tools": True,
                "input": ["text", "image"],
                "output": ["text"],
                "reasoning": {"supported": True},
            },
            "compatibility": {
                "reasoningField": "reasoning_content",
                "maxTokensField": "max_tokens",
            },
            "limit": {
                "context": 1000000,
                "output": 384000,
            },
            "variants": DEFAULT_VARIANTS,
        }

    providers["opencode-go-summary"] = {
        "name": "OpenCode Go · CoT Summary",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {
            "baseURL": f"http://{proxy_host}:{proxy_port}/openai/v1",
            "apiKey": "cot-proxy-local",
            "headerTimeout": 600000,
            "chunkTimeout": 600000,
        },
        "compatibility": {
            "reasoningField": "reasoning_content",
            "maxTokensField": "max_tokens",
        },
        "models": model_entries,
    }

    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"path": str(cfg_path), "models": unique_models}
