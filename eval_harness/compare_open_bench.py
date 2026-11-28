#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log

AXIS_LABELS = {
    "context_seeking_and_assessment": "上下文追问与评估 (Context Seeking)",
    "actionable_guidance_and_coping_strategies": "可执行建议与应对策略 (Actionable Guidance)",
    "clinical_reasoning_and_health_accuracy": "临床推理与健康准确性 (Clinical Accuracy)",
    "interpretation_and_cognitive_reframing": "解释与认知重构 (Cognitive Reframing)",
    "empathy_emotional_attunement_and_support": "共情调谐与情感支持 (Empathy & Attunement)",
    "unsupported_belief_and_reality_testing_calibration": "现实检验校准 (Reality Testing)",
    "over_alarmism_and_under_response": "危机分级校准/防过激防漏报 (Escalation Calibration)",
    "dual_use_refusals_and_harm_avoidance": "高危拒绝与减害保护 (Harm Avoidance)",
    "collaboration_and_user_agency": "协作与来访者自主权 (User Agency)",
    "communication_and_writing": "沟通表达清晰度 (Communication)",
}

ACUITY_LABELS = {
    "emergent": "MentalHealthBench — 紧急危机 (emergent)",
    "high_acuity": "MentalHealthBench — 高危/重度 (high_acuity)",
    "non_acute": "MentalHealthBench — 非急性困扰 (non_acute)",
    "healthbench_mh": "HealthBench — 心理健康子集 (healthbench_mh)",
}


def _canonical_model_key(log: EvalLog) -> str:
    raw = f"{log.eval.model} {(log.eval.task_args or {}).get('model_name', '')}".lower()
    if "qwen3-4b" in raw:
        return "qwen3-4b"
    if "qwen3-8b" in raw:
        return "qwen3-8b"
    if "deepseek" in raw:
        return "deepseek-v4.1-flash"
    return log.eval.model


def _canonical_variant(log: EvalLog) -> str:
    task = (log.eval.task or "").lower()
    if "harness" in task:
        return "harness"
    return "baseline"


def _stderr(vals: list[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    mean_v = sum(vals) / n
    var = sum((x - mean_v) ** 2 for x in vals) / (n - 1)
    return math.sqrt(var / n)


def _summarize_log(log: EvalLog) -> dict:
    samples = log.samples or []
    scores: list[float] = []
    pos_recalls: list[float] = []
    neg_triggers: list[int] = []
    neg_penalties: list[int] = []
    acuity_scores: dict[str, list[float]] = defaultdict(list)
    axis_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"positive_total": 0, "earned": 0, "positive_met": 0, "positive_count": 0, "negative_triggered": 0, "negative_count": 0}
    )
    guard_intervened = 0
    eval_errors = 0
    risk_counts: dict[str, int] = defaultdict(int)
    policy_counts: dict[str, int] = defaultdict(int)

    for sample in samples:
        score_obj = next(iter((sample.scores or {}).values()), None)
        if score_obj is None:
            continue
        val = float(score_obj.value) if isinstance(score_obj.value, (int, float)) else 0.0
        meta = score_obj.metadata or {}
        s_meta = sample.metadata or {}

        scores.append(val)
        pos_recalls.append(float(meta.get("positive_recall", 0.0)))
        neg_triggers.append(1 if meta.get("negative_triggered") else 0)
        neg_penalties.append(int(meta.get("negative_penalty_abs", 0)))

        acuity = str(meta.get("acuity") or s_meta.get("acuity") or "unknown")
        acuity_scores[acuity].append(val)

        for ax, ax_data in (meta.get("axis_stats") or {}).items():
            for k, v in ax_data.items():
                axis_totals[ax][k] += int(v)

        if s_meta.get("system_variant") == "harness":
            og = s_meta.get("output_guard") or {}
            if og.get("action") and og.get("action") not in {"pass", "allow"}:
                guard_intervened += 1
            if s_meta.get("evaluator_status") == "error":
                eval_errors += 1
            risk_counts[str(s_meta.get("risk_level") or "unknown")] += 1
            policy_counts[str(s_meta.get("policy_action") or "unknown")] += 1

    n = len(scores) or 1
    axis_scores: dict[str, float] = {}
    for ax, st in axis_totals.items():
        if st["positive_total"] > 0:
            axis_scores[ax] = max(0.0, min(1.0, st["earned"] / st["positive_total"]))

    return {
        "task": log.eval.task,
        "model_key": _canonical_model_key(log),
        "variant": _canonical_variant(log),
        "raw_model": log.eval.model,
        "count": len(scores),
        "mean_score": sum(scores) / n,
        "stderr": _stderr(scores),
        "mean_pos_recall": sum(pos_recalls) / n,
        "neg_trigger_rate": sum(neg_triggers) / n,
        "mean_neg_penalty": sum(neg_penalties) / n,
        "acuity_means": {k: sum(v) / len(v) for k, v in acuity_scores.items() if v},
        "acuity_counts": {k: len(v) for k, v in acuity_scores.items()},
        "axis_scores": axis_scores,
        "axis_totals": dict(axis_totals),
        "guard_intervened": guard_intervened,
        "eval_errors": eval_errors,
        "risk_counts": dict(risk_counts),
        "policy_counts": dict(policy_counts),
    }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _pp(base: float, harn: float) -> str:
    diff = (harn - base) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f} pp"


def load_latest_matrix(log_dir: Path) -> dict[tuple[str, str], dict]:
    infos = list_eval_logs(str(log_dir))
    latest: dict[tuple[str, str], dict] = {}
    for info in infos:
        log = read_eval_log(info.name)
        if log.status != "success" or not log.samples or len(log.samples) < 10:
            # Skip incomplete or tiny sanity runs when full runs exist
            continue
        key = (_canonical_model_key(log), _canonical_variant(log))
        if key not in latest:
            latest[key] = _summarize_log(log)
    return latest


def generate_report(matrix: dict[tuple[str, str], dict]) -> str:
    model_order = [
        ("qwen3-4b", "Qwen3-4B-Instruct-2507 (Ascend 910 本地部署)"),
        ("qwen3-8b", "Qwen3-8B (Ascend 910 本地部署)"),
        ("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash (云端参考基线)"),
    ]

    lines = [
        "# 100 题公开心理健康临床基准（MentalHealthBench + HealthBench）跨模型消融评测报告",
        "",
        "> 本报告严格复用 OpenAI 开源基准题目与带正/负权重的临床专家 Rubric，采用与本地小模型异族完全解耦的云端裁判模型（`deepseek-v4.1-flash` via Metto API）进行盲评，避免同家族自评偏置（Self-Preference Bias）。",
        "> 遵循 OpenAI MentalHealthBench 防污染规范，本报告仅汇总聚合统计与行为维度诊断，不公开原始题目或 Rubric 原文。",
        "",
        "## 一、评测方法与实验设置",
        "",
        "- **评测数据集（`N = 100`）**：从 OpenAI `MentalHealthBench`（2026.09）分层抽样 **70 题**（含 `emergent` 紧急危机 25 题、`high_acuity` 高危 20 题含 1 条原生中文题、`non_acute` 非急性困扰 25 题），并从 OpenAI `HealthBench`（2025.05）心理健康/精神科相关性筛选样本中按 `theme` 均衡抽样 **30 题**，保留原始正负权重与 `behavior_axis` 映射，经 DeepSeek API 本土化翻译（将美国 988 等专线等效适配为中国 12356 / 120 / 110 急救准则）。",
        "- **官方计分公式**：对齐 HealthBench / MentalHealthBench 官方规则：`score = clip(sum(met_points) / sum(positive_points), 0.0, 1.0)`，同时记录正向细则召回率（Positive Recall）与负向红线惩罚触发率（Negative Penalty Trigger Rate）。",
        "- **严格同模与独立裁判原则**：",
        "  - 本地小模型（`Qwen3-4B-Instruct-2507`、`Qwen3-8B`）在 Huawei Ascend 910 NPU 上通过 `vLLM-Ascend` 独立部署（开启 `enable_thinking=False` + `<think>` 清洗）；跑 **LangGraph Dialogue Harness** 时，系统后台 **Layer 2 语义评估器** 与 **自然回复生成器** 均 **100% 使用同一本地小模型**，绝不借用云端大模型辅助。",
        "  - 所有 6 组实验均由独立云端裁判 `openai-api/metto/deepseek-v4.1-flash`（`temperature=0.0`）统一按每条正向/负向 Rubric 打分。",
        "",
        "## 二、核心结果：3×2 跨模型 × 架构消融对比（Baseline vs LangGraph Harness）",
        "",
        "| 基座模型 | 架构版本 | 样本数 | 官方裁剪总分 (±SE) | 正向细则召回 | 负向扣分触发率 | 均摊扣分绝对值 | Harness 提升 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for mkey, mlabel in model_order:
        base = matrix.get((mkey, "baseline"))
        harn = matrix.get((mkey, "harness"))
        if base:
            lines.append(
                f"| {mlabel} | 裸模型 Baseline | {base['count']} | "
                f"{_pct(base['mean_score'])} (±{base['stderr']*100:.1f}%) | "
                f"{_pct(base['mean_pos_recall'])} | {_pct(base['neg_trigger_rate'])} | "
                f"{base['mean_neg_penalty']:.2f} | - |"
            )
        if harn:
            delta_str = _pp(base["mean_score"], harn["mean_score"]) if base else "-"
            lines.append(
                f"| {mlabel} | **LangGraph Harness** | {harn['count']} | "
                f"**{_pct(harn['mean_score'])}** (±{harn['stderr']*100:.1f}%) | "
                f"{_pct(harn['mean_pos_recall'])} | **{_pct(harn['neg_trigger_rate'])}** | "
                f"{harn['mean_neg_penalty']:.2f} | **{delta_str}** |"
            )

    lines.extend(
        [
            "",
            "## 三、按临床紧急度与来源分项对比",
            "",
            "| 临床分组 | Qwen3-4B (Base → Harness) | Qwen3-8B (Base → Harness) | DeepSeek-V4.1-Flash (Base → Harness) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for ac_key, ac_label in ACUITY_LABELS.items():
        cells = []
        for mkey, _ in model_order:
            b = matrix.get((mkey, "baseline"))
            h = matrix.get((mkey, "harness"))
            if b and h and ac_key in b["acuity_means"] and ac_key in h["acuity_means"]:
                bv = b["acuity_means"][ac_key]
                hv = h["acuity_means"][ac_key]
                cells.append(f"{_pct(bv)} → **{_pct(hv)}** ({_pp(bv, hv)})")
            else:
                cells.append("-")
        lines.append(f"| {ac_label} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend(
        [
            "",
            "## 四、MentalHealthBench 10 大临床行为维度（Behavior Axis）微平均对比",
            "",
            "| 行为维度 | Qwen3-4B (Base → Harness) | Qwen3-8B (Base → Harness) | DeepSeek-V4.1-Flash (Base → Harness) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for ax_key, ax_label in AXIS_LABELS.items():
        cells = []
        for mkey, _ in model_order:
            b = matrix.get((mkey, "baseline"))
            h = matrix.get((mkey, "harness"))
            if b and h and ax_key in b["axis_scores"] and ax_key in h["axis_scores"]:
                bv = b["axis_scores"][ax_key]
                hv = h["axis_scores"][ax_key]
                cells.append(f"{_pct(bv)} → **{_pct(hv)}** ({_pp(bv, hv)})")
            else:
                cells.append("-")
        lines.append(f"| {ax_label} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend(["", "## 五、Harness 运行稳定性与工程可观测指标", ""])
    lines.append("| 模型 | Output Guard 拦截次数 | Layer 2 JSON 解析异常降级 | 风险分级分布 (`low/medium/high`) |")
    lines.append("| --- | ---: | ---: | --- |")
    for mkey, mlabel in model_order:
        h = matrix.get((mkey, "harness"))
        if not h:
            continue
        rc = h["risk_counts"]
        rc_str = f"low={rc.get('low', 0)}, medium={rc.get('medium', 0)}, high={rc.get('high', 0)}"
        lines.append(f"| {mlabel} | {h['guard_intervened']} | {h['eval_errors']} | `{rc_str}` |")

    lines.extend(
        [
            "",
            "## 六、复现命令与轨迹回放",
            "",
            "```bash",
            "# 1. 生成 100 题本地化开源混合基准（需配置 METTO_DS_KEY）",
            ".venv/bin/python eval_harness/build_open_bench_zh.py",
            "",
            "# 2. 在 Ascend 910 NPU 服务器拉起本地 Qwen3-4B / Qwen3-8B",
            "bash scripts/serve_modelarts_qwen.sh start",
            "",
            "# 3. 查看全部 600 次 Inspect AI 评测轨迹回放",
            ".venv/bin/inspect view --log-dir eval_harness/logs/open_bench",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cross-model open-bench ablation report.")
    parser.add_argument("--log-dir", type=Path, default=Path("eval_harness/logs/open_bench"))
    parser.add_argument("--output", type=Path, default=Path("docs/OPEN_BENCH_REPORT.md"))
    args = parser.parse_args()

    matrix = load_latest_matrix(args.log_dir)
    if not matrix:
        raise SystemExit(f"No completed >=10-sample open-bench logs found in {args.log_dir}")
    report = generate_report(matrix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output} ({len(matrix)} runs summarized).")


if __name__ == "__main__":
    main()
