"""Backward-compatibility shim for `product_app.llm_client`.

New code should import `DialogueLLMClient` from `product_app.llm_client`.
"""

from __future__ import annotations

from product_app.llm_client import (
    DialogueLLMClient,
    _chunk_text,
    _fallback_final_profile,
    _sanitize_evaluator_payload,
    _sanitize_final_profile_payload,
    _strip_json_fences,
    _strip_thinking_tags,
)
from product_app.prompts import (
    EVALUATOR_SYSTEM_PROMPT,
    FINAL_PROFILE_SYSTEM_PROMPT,
    fallback_reply as _fallback_reply,
    fallback_stop_reply as _fallback_stop_reply,
    fallback_topic_reply as _fallback_topic_reply,
)

DeepSeekChatClient = DialogueLLMClient

__all__ = [
    "DialogueLLMClient",
    "DeepSeekChatClient",
    "EVALUATOR_SYSTEM_PROMPT",
    "FINAL_PROFILE_SYSTEM_PROMPT",
    "_chunk_text",
    "_fallback_final_profile",
    "_fallback_reply",
    "_fallback_stop_reply",
    "_fallback_topic_reply",
    "_sanitize_evaluator_payload",
    "_sanitize_final_profile_payload",
    "_strip_json_fences",
    "_strip_thinking_tags",
]
