from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Proxy bind settings
    proxy_host: str = "127.0.0.1"
    proxy_port: int = 18765

    # Upstream OpenCode Go endpoints
    upstream_anthropic_url: str = "https://opencode.ai/inference/go/anthropic"
    upstream_openai_url: str = "https://opencode.ai/inference/go/openai"
    # "from-claude-settings" reads env.ANTHROPIC_AUTH_TOKEN from ~/.claude/settings.json when client sends placeholder/no key
    upstream_api_key: str = "from-claude-settings"
    default_opencode_session: str = "ses_cot_proxy_local"
    upstream_timeout_sec: float = 600.0

    # Summarizer settings (OpenAI-compatible /v1/chat/completions)
    summarizer_mode: Literal["llm", "passthrough", "mock"] = "llm"
    summarizer_base_url: str = "http://127.0.0.1:8081/v1"
    # Use "local" for local llama-server, or "inherit" to reuse upstream API key for cloud summarizers
    summarizer_api_key: str = "local"
    summarizer_model: str = "minicpm5-1b-cot-summary"
    summarizer_disable_thinking: bool = True
    summarizer_reasoning_effort: str = ""
    summary_style: Literal["zh_hybrid", "zh_wozai", "zh_outline", "en_im"] = "zh_hybrid"
    min_steps_between_headers: int = 2
    summarizer_max_tokens: int = 110
    summarizer_temperature: float = 0.1
    summarizer_timeout_sec: float = 12.0

    # Local llama-server paths (override via .env for your local installation)
    llama_server_bin: str = "llama-server"
    local_model_1b_path: str = "models/MiniCPM5-1B-cot-summary-UDQ8.gguf"
    local_model_2b_path: str = "models/MiniCPM5-2B-cot-summary-UDQ8.gguf"
    local_summarizer_port: int = 8081

    # Streaming chunker parameters (reused verbatim in Phase 1 data slicing)
    chunk_min_chars: int = 160
    chunk_soft_chars: int = 360
    chunk_hard_chars: int = 1200
    chunk_idle_flush_sec: float = 2.0
    chunk_idle_min_chars: int = 120
    final_flush_timeout_sec: float = 0.8

    # Shadow replay, live state, & trace recording
    enable_shadow_replay: bool = True
    shadow_cache_max_entries: int = 4096
    shadow_cache_db: Path = Path("shadow_cache.db")
    trace_enabled: bool = True
    trace_log_dir: Path = Path("traces")
    state_file: Path = Path("proxy_state.json")


def load_settings() -> Settings:
    return Settings()
