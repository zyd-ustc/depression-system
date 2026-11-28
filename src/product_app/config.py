from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _default_db_path() -> str:
    return str(ROOT_DIR / "data" / "product_app.sqlite3")


def _env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def normalize_openai_base_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return "https://metto-api.com/v1"
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def is_placeholder_api_key(key: str) -> bool:
    cleaned = (key or "").strip()
    if not cleaned:
        return True
    return cleaned.upper().startswith("REPLACE_WITH_")


class ProductSettings:
    """Environment-backed settings for the dialogue harness product app."""

    APP_NAME = "心理对话协助 · 支持性对话与结构化梳理"
    APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
    APP_SECRET = os.getenv("APP_SECRET", "dev-secret-change-in-production")
    TOKEN_EXPIRE_HOURS = int(os.getenv("TOKEN_EXPIRE_HOURS", "168"))
    CONSENT_VERSION = os.getenv("CONSENT_VERSION", "v1.0")
    DATABASE_URL = os.getenv("PRODUCT_DB_PATH") or os.getenv("PRODUCT_DATABASE_URL") or _default_db_path()
    ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
    ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123456")

    # Pluggable LLM provider settings (deepseek | glm | kimi | gpt | gemini | local | custom)
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
    LLM_BASE_URL = (os.getenv("LLM_BASE_URL") or os.getenv("METTO_BASE_URL") or "").strip()
    LLM_API_KEY = (os.getenv("LLM_API_KEY") or "").strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
    LLM_EVAL_MODEL = os.getenv("LLM_EVAL_MODEL", "").strip()
    LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60")))
    LLM_DISABLE_THINKING = _env_bool("LLM_DISABLE_THINKING", "0")
    METTO_GLM_KEY = (os.getenv("METTO_GLM_KEY") or os.getenv("GLM_API_KEY") or "").strip()

    # Legacy DeepSeek aliases preserved for full backward compatibility
    DEEPSEEK_API_KEY = (os.getenv("DEEPSEEK_API_KEY") or os.getenv("METTO_DS_KEY") or "").strip()
    DEEPSEEK_BASE_URL = (
        os.getenv("DEEPSEEK_BASE_URL") or os.getenv("METTO_BASE_URL") or "https://metto-api.com"
    ).strip()
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4.1-flash").strip()
    DEEPSEEK_EVAL_MODEL = os.getenv("DEEPSEEK_EVAL_MODEL", "").strip()
    DEEPSEEK_TIMEOUT_SECONDS = float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60"))

    MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "40"))

    MINI_RAG_ENABLED = _env_bool("MINI_RAG_ENABLED", "1")
    MINI_RAG_KNOWLEDGE_DIR = os.getenv("MINI_RAG_KNOWLEDGE_DIR", str(ROOT_DIR / "data" / "knowledge"))
    MINI_RAG_DB_PATH = os.getenv("MINI_RAG_DB_PATH", str(ROOT_DIR / "data" / "knowledge_index.db"))
    MINI_RAG_TOP_K = int(os.getenv("MINI_RAG_TOP_K", "3"))
    MINI_RAG_MAX_CHARS = int(os.getenv("MINI_RAG_MAX_CHARS", "1800"))


settings = ProductSettings()

_INSECURE_SECRETS = {"", "dev-secret-change-in-production", "vercel-demo-change-me"}
_INSECURE_ADMIN_PASSWORDS = {"", "admin123456"}


def validate_production_settings() -> None:
    if settings.APP_ENV != "production":
        return
    if settings.APP_SECRET in _INSECURE_SECRETS or len(settings.APP_SECRET) < 16:
        raise RuntimeError("APP_SECRET must be set to a strong secret (>=16 chars) when APP_ENV=production")
    if settings.ADMIN_PASSWORD in _INSECURE_ADMIN_PASSWORDS or len(settings.ADMIN_PASSWORD) < 10:
        raise RuntimeError("ADMIN_PASSWORD must be changed from default (>=10 chars) when APP_ENV=production")
