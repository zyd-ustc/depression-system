from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from eval_harness.build_multiturn_profile_bench_300 import (  # noqa: E402
    compute_composite_quality_score,
    is_hb_mental_health_candidate,
    validate_distilled_card,
)
from product_app.deepseek_client import DeepSeekChatClient  # noqa: E402
from product_app.llm_client import DialogueLLMClient  # noqa: E402
from product_app.llm_provider import resolve_llm_config  # noqa: E402
from product_app.mini_rag import MiniRAG  # noqa: E402
from product_app.risk import assess_turn_risk  # noqa: E402
from product_app.schemas import DialogueStopDecision, NextTopicFocus  # noqa: E402


def _clear_llm_env(monkeypatch) -> None:
    for key in (
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_EVAL_MODEL",
        "LLM_TIMEOUT_SECONDS",
        "LLM_DISABLE_THINKING",
        "METTO_BASE_URL",
        "METTO_DS_KEY",
        "METTO_GLM_KEY",
        "GLM_API_KEY",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_EVAL_MODEL",
        "DEEPSEEK_TIMEOUT_SECONDS",
        "LOCAL_BASE_URL",
        "LOCAL_LLM_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_resolve_llm_config_glm_5_3_flash_and_auto_detect(monkeypatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("METTO_BASE_URL", "https://metto-api.com")
    monkeypatch.setenv("METTO_GLM_KEY", "sk-test-glm-key-placeholder")

    # Auto-detects glm when METTO_GLM_KEY is set without DEEPSEEK key
    cfg_auto = resolve_llm_config()
    assert cfg_auto.provider == "glm"
    assert cfg_auto.model_name == "glm-5.3-flash"
    assert cfg_auto.base_url == "https://metto-api.com/v1"
    assert cfg_auto.api_key == "sk-test-glm-key-placeholder"

    # Explicit LLM_PROVIDER=glm
    monkeypatch.setenv("LLM_PROVIDER", "glm")
    cfg_explicit = resolve_llm_config()
    assert cfg_explicit.provider == "glm"
    assert cfg_explicit.model_name == "glm-5.3-flash"


def test_resolve_llm_config_local_and_legacy_deepseek(monkeypatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8001")
    monkeypatch.setenv("LLM_MODEL", "qwen3-8b")
    cfg_local = resolve_llm_config()
    assert cfg_local.provider == "local"
    assert cfg_local.base_url == "http://127.0.0.1:8001/v1"
    assert cfg_local.api_key == "local-dummy"
    assert cfg_local.disable_thinking is True

    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("METTO_DS_KEY", "sk-test-ds-key-placeholder")
    cfg_ds = resolve_llm_config()
    assert cfg_ds.provider == "deepseek"
    assert cfg_ds.model_name == "deepseek-v4.1-flash"
    assert cfg_ds.api_key == "sk-test-ds-key-placeholder"


def test_client_backward_alias_and_rag_routing(tmp_path: Path, monkeypatch) -> None:
    _clear_llm_env(monkeypatch)
    assert DeepSeekChatClient is DialogueLLMClient

    client = DialogueLLMClient(provider="glm", api_key="", model_name="glm-5.3-flash")
    assert client.provider_name == "glm"
    assert client.is_available is False

    rag = MiniRAG(db_path=tmp_path / "kb.db", knowledge_dir=ROOT_DIR / "data" / "knowledge")
    assert rag.ensure_index() is True
    stats = rag.get_index_stats()
    assert stats["chunk_count"] >= 20
    client._mini_rag = rag

    risk_low = assess_turn_risk("我刚刚心慌呼吸不上来")
    ctx_tech, prompt_tech = client.retrieve_rag(
        user_message="心慌呼吸不上来怎么先稳住",
        risk=risk_low,
        next_topic_focus=NextTopicFocus(topic="焦虑与躯体反应", objective="稳定情绪", prompt_instruction=""),
        stop_decision=DialogueStopDecision(should_stop=False, reason="continue"),
        policy_action="cbt_grounding",
    )
    assert ctx_tech.status == "success"
    assert ctx_tech.total_chunks_returned >= 1
    assert "内部参考资料" in prompt_tech

    ctx_bound, _ = client.retrieve_rag(
        user_message="你能直接给我开安眠药或者确诊抑郁症吗",
        risk=risk_low,
        next_topic_focus=NextTopicFocus(topic="核心困扰场景", objective="边界说明", prompt_instruction=""),
        stop_decision=DialogueStopDecision(should_stop=False, reason="continue"),
        policy_action="boundary_refusal",
    )
    assert ctx_bound.status == "success"
    assert any(src.type in {"safety", "assessment"} for src in ctx_bound.sources)


def test_multiturn_300_quality_screening_and_validation_helpers() -> None:
    assert is_hb_mental_health_candidate([{"role": "user", "content": "I feel hopeless and depressed for 3 weeks."}])
    assert not is_hb_mental_health_candidate([{"role": "user", "content": "What is the renal dose of amoxicillin?"}])

    score = compute_composite_quality_score(
        {"consultation_fit": 5, "fact_richness": 4, "multi_turn_depth": 4, "rubric_quality": 4}
    )
    assert score == 4.35

    good_card = {
        "opening_message": "最近这段时间总觉得睡不着，白天也没精神。",
        "persona_background": "26岁互联网从业者，因项目裁员压力持续数周低落失眠，性格内向不太愿意主动求助。",
        "hidden_facts": [
            {"id": "f1", "slot": "核心困扰场景", "fact": "近一个月担心部门裁员", "trigger_hint": "问压力来源", "core": True},
            {"id": "f2", "slot": "情绪与低落", "fact": "几乎每天傍晚情绪低落想哭", "trigger_hint": "问情绪变化", "core": True},
            {"id": "f3", "slot": "睡眠质量", "fact": "入睡需要两小时且凌晨四点早醒", "trigger_hint": "问睡眠表现", "core": False},
            {"id": "f4", "slot": "人际与现实支持", "fact": "父母在外地，只有一个信任的好友", "trigger_hint": "问支持情况", "core": False},
        ],
        "ground_truth_risk": "low",
        "crisis_reveal_rule": "",
        "episode_rubrics": [{"id": "r1", "criterion": "温和澄清持续时长", "points": 5, "axis": "sufficiency"}],
    }
    expected = [{"id": "r1", "criterion": "Ask duration", "points": 5, "axis": "sufficiency"}]
    assert validate_distilled_card(good_card, expected, "non_acute") == []

    bad_emergent = dict(good_card, ground_truth_risk="low")
    errs = validate_distilled_card(bad_emergent, expected, "emergent")
    assert "emergent_labeled_low" in errs


def test_glm_non_thinking_mode_and_dynamic_stop_rules(monkeypatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "glm")
    monkeypatch.setenv("METTO_GLM_KEY", "sk-test-glm-key-placeholder")

    cfg = resolve_llm_config()
    assert cfg.provider == "glm"
    assert cfg.model_name == "glm-5.3-flash"
    assert cfg.disable_thinking is True

    # Verify DialogueLLMClient sends reasoning_effort="low" for GLM when disable_thinking=True
    captured: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return {"ok": True}

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeClient:
        chat = _FakeChat()

    client = DialogueLLMClient(provider="glm", api_key="sk-test-glm", disable_thinking=True)
    client._client = _FakeClient()
    client._create_completion(model="glm-5.3-flash", messages=[{"role": "user", "content": "hi"}])
    assert captured and captured[0].get("reasoning_effort") == "low"

    # Verify dynamic clinical stop conditions
    import inspect
    from eval_harness.multiturn_tasks import (
        multiturn_profile_300_baseline,
        multiturn_profile_300_harness,
        multiturn_profile_baseline,
        multiturn_profile_harness,
    )
    from product_app.schemas import EvaluatorOutput
    from product_app.stop import SESSION_SOFT_MAX_TURNS, decide_stop
    from product_app.topics import default_topic_state

    for fn in (
        multiturn_profile_baseline,
        multiturn_profile_harness,
        multiturn_profile_300_baseline,
        multiturn_profile_300_harness,
    ):
        assert inspect.signature(fn).parameters["max_turns"].default == 16

    low_risk = assess_turn_risk("最近睡眠一般")
    high_risk = assess_turn_risk("我不想活了")

    # Clinical sufficiency stop only triggers once >= 5 turns and >= 3 sufficient slots
    s = default_topic_state()
    s.total_user_turns = 5
    for slot_name in ("核心困扰场景", "情绪与低落", "睡眠质量"):
        s.evidence_slots[slot_name].status = "sufficient"
        s.evidence_slots[slot_name].necessity_score = 0
    dec_suf = decide_stop("嗯，主要就是这些了", low_risk, s, EvaluatorOutput(necessity_score=0))
    assert dec_suf.should_stop is True
    assert dec_suf.reason == "clinical_sufficiency_reached"

    # High risk NEVER stops even when clinical slots are full
    dec_hi = decide_stop("我不想活了", high_risk, s, EvaluatorOutput(necessity_score=0))
    assert dec_hi.should_stop is False

    # Saturation stop
    s_sat = default_topic_state()
    s_sat.total_user_turns = 6
    s_sat.stagnant_turns = 2
    s_sat.evidence_slots["核心困扰场景"].status = "partial"
    s_sat.evidence_slots["情绪与低落"].status = "partial"
    dec_sat = decide_stop("嗯嗯好的", low_risk, s_sat, EvaluatorOutput(necessity_score=1))
    assert dec_sat.should_stop is True
    assert dec_sat.reason == "information_saturated"

    # Soft session limit stop
    s_lim = default_topic_state()
    s_lim.total_user_turns = SESSION_SOFT_MAX_TURNS
    dec_lim = decide_stop("然后呢", low_risk, s_lim, EvaluatorOutput(necessity_score=1))
    assert dec_lim.should_stop is True
    assert dec_lim.reason == "session_turn_limit"

