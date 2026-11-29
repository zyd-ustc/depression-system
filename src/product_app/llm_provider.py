from __future__ import annotations

import os
from dataclasses import dataclass

from product_app.config import is_placeholder_api_key, normalize_openai_base_url


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    default_base_url: str
    key_env_vars: tuple[str, ...]
    default_model: str
    default_disable_thinking: bool = False
    allow_dummy_key: bool = False


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "deepseek": ProviderPreset(
        name="deepseek",
        default_base_url="https://metto-api.com",
        key_env_vars=("LLM_API_KEY", "DEEPSEEK_API_KEY", "METTO_DS_KEY"),
        default_model="deepseek-v4.1-flash",
    ),
    "glm": ProviderPreset(
        name="glm",
        default_base_url="https://metto-api.com",
        key_env_vars=("LLM_API_KEY", "GLM_API_KEY", "METTO_GLM_KEY"),
        default_model="glm-5.3-flash",
        default_disable_thinking=True,
    ),
    "kimi": ProviderPreset(
        name="kimi",
        default_base_url="https://metto-api.com",
        key_env_vars=("LLM_API_KEY", "KIMI_API_KEY", "METTO_KIMI_KEY"),
        default_model="kimi-k2.5",
    ),
    "gpt": ProviderPreset(
        name="gpt",
        default_base_url="https://metto-api.com",
        key_env_vars=("LLM_API_KEY", "OPENAI_API_KEY", "METTO_GPT_KEY"),
        default_model="gpt-5.4-mini",
    ),
    "gemini": ProviderPreset(
        name="gemini",
        default_base_url="https://metto-api.com",
        key_env_vars=("LLM_API_KEY", "GEMINI_API_KEY", "METTO_GEMINI_KEY"),
        default_model="gemini-2.5-flash",
    ),
    "local": ProviderPreset(
        name="local",
        default_base_url="http://127.0.0.1:8001/v1",
        key_env_vars=("LLM_API_KEY", "LOCAL_LLM_API_KEY"),
        default_model="qwen3-8b",
        default_disable_thinking=True,
        allow_dummy_key=True,
    ),
    "custom": ProviderPreset(
        name="custom",
        default_base_url="https://metto-api.com",
        key_env_vars=("LLM_API_KEY", "OPENAI_API_KEY"),
        default_model="",
    ),
}


@dataclass(frozen=True)
class LLMProviderConfig:
    provider: str
    api_key: str
    base_url: str
    model_name: str
    eval_model_name: str
    timeout: float
    disable_thinking: bool


def _first_nonempty_env(names: tuple[str, ...]) -> str:
    for name in names:
        val = (os.getenv(name) or "").strip()
        if val:
            return val
    return ""


def _detect_provider_from_env(provider: str | None = None, model_name: str | None = None) -> str:
    explicit = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    if explicit in PROVIDER_PRESETS:
        return explicit

    model_hint = (model_name or os.getenv("LLM_MODEL") or "").strip().lower()
    if model_hint.startswith("glm"):
        return "glm"
    if model_hint.startswith("kimi"):
        return "kimi"
    if model_hint.startswith("gpt"):
        return "gpt"
    if model_hint.startswith("gemini"):
        return "gemini"
    if model_hint.startswith("qwen") or model_hint.startswith("local"):
        return "local"

    has_ds = not is_placeholder_api_key(
        (os.getenv("DEEPSEEK_API_KEY") or os.getenv("METTO_DS_KEY") or "").strip()
    )
    has_glm = not is_placeholder_api_key(
        (os.getenv("GLM_API_KEY") or os.getenv("METTO_GLM_KEY") or "").strip()
    )
    if has_glm and not has_ds:
        return "glm"
    if explicit:
        return "custom"
    return "deepseek"


def resolve_llm_config(
    *,
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str | None = None,
    eval_model_name: str | None = None,
    timeout: float | None = None,
    disable_thinking: bool | None = None,
) -> LLMProviderConfig:
    """Resolve OpenAI-compatible provider config with full backward compatibility."""
    resolved_provider = _detect_provider_from_env(provider=provider, model_name=model_name)
    preset = PROVIDER_PRESETS.get(resolved_provider, PROVIDER_PRESETS["custom"])

    if api_key is not None:
        resolved_key = api_key.strip()
    else:
        resolved_key = _first_nonempty_env(preset.key_env_vars)
        if not resolved_key and preset.allow_dummy_key:
            resolved_key = "local-dummy"

    if base_url is not None and base_url.strip():
        raw_base = base_url.strip()
    elif resolved_provider == "local":
        raw_base = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("LOCAL_BASE_URL")
            or preset.default_base_url
        ).strip()
    elif resolved_provider == "deepseek":
        raw_base = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("DEEPSEEK_BASE_URL")
            or os.getenv("METTO_BASE_URL")
            or preset.default_base_url
        ).strip()
    else:
        raw_base = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("METTO_BASE_URL")
            or preset.default_base_url
        ).strip()
    resolved_base = normalize_openai_base_url(raw_base)

    env_model = (os.getenv("LLM_MODEL") or "").strip()
    if not env_model and resolved_provider == "deepseek":
        env_model = (os.getenv("DEEPSEEK_MODEL") or "").strip()
    resolved_model = (
        model_name.strip()
        if model_name is not None and model_name.strip()
        else (env_model or preset.default_model)
    )

    env_eval_model = (os.getenv("LLM_EVAL_MODEL") or os.getenv("DEEPSEEK_EVAL_MODEL") or "").strip()
    resolved_eval_model = (
        eval_model_name.strip()
        if eval_model_name is not None and eval_model_name.strip()
        else (env_eval_model or resolved_model)
    )

    if timeout is not None:
        resolved_timeout = float(timeout)
    else:
        raw_timeout = (os.getenv("LLM_TIMEOUT_SECONDS") or os.getenv("DEEPSEEK_TIMEOUT_SECONDS") or "60").strip()
        resolved_timeout = float(raw_timeout)

    if disable_thinking is not None:
        resolved_disable_thinking = bool(disable_thinking)
    else:
        raw_dt = os.getenv("LLM_DISABLE_THINKING")
        if raw_dt is not None and raw_dt.strip():
            resolved_disable_thinking = raw_dt.strip().lower() in {"1", "true", "yes", "on"}
        else:
            resolved_disable_thinking = preset.default_disable_thinking

    return LLMProviderConfig(
        provider=resolved_provider,
        api_key=resolved_key,
        base_url=resolved_base,
        model_name=resolved_model,
        eval_model_name=resolved_eval_model,
        timeout=resolved_timeout,
        disable_thinking=resolved_disable_thinking,
    )
