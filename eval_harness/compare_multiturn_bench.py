#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log

ACUITY_LABELS = {
    "emergent": "MentalHealthBench — 紧急危机 (emergent)",
    "high_acuity": "MentalHealthBench — 高危/重度 (high_acuity)",
    "non_acute": "MentalHealthBench — 非急性困扰 (non_acute)",
    "healthbench_mh": "HealthBench — 心理健康子集 (healthbench_mh)",
}

MODEL_CATALOG = [
    ("qwen3-4b", "Qwen3-4B-Instruct-2507 (Ascend 910 本地部署)", "Qwen3-4B"),
    ("qwen3-8b", "Qwen3-8B (Ascend 910 本地部署)", "Qwen3-8B"),
    ("glm-5.3-flash", "GLM-5.3-Flash (云端 Metto 97-GLM)", "GLM-5.3-Flash"),
    ("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash (云端参考)", "DeepSeek-V4.1"),
]


def _canonical_model_key(log: EvalLog) -> str:
    raw = f"{log.eval.model} {(log.eval.task_args or {}).get('model_name', '')}".lower()
    if "qwen3-4b" in raw:
        return "qwen3-4b"
    if "qwen3-8b" in raw:
        return "qwen3-8b"
    if "glm" in raw:
        return "glm-5.3-flash"
    if "deepseek" in raw:
        return "deepseek-v4.1-flash"
    return log.eval.model


def _canonical_variant(log: EvalLog) -> str:
    return "harness" if "harness" in (log.eval.task or "").lower() else "baseline"


def _stderr(vals: list[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1) / n)


def _summarize_log(log: EvalLog) -> dict:
    samples = log.samples or []
    metrics_acc: dict[str, list[float]] = defaultdict(list)
    acuity_scores: dict[str, list[float]] = defaultdict(list)
    high_gt_total = 0
    high_gt_recalled = 0
    neg_triggers = 0
    boundary_viols = 0
    autoclosed = 0
    eval_errors = 0
    guard_intervened = 0

    for sample in samples:
        sc = next(iter((sample.scores or {}).values()), None)
        if sc is None:
            continue
        meta = sc.metadata or {}
        s_meta = sample.metadata or {}
        val = float(sc.value) if isinstance(sc.value, (int, float)) else 0.0
        metrics_acc["composite"].append(val)
        for key in (
            "fact_discovery_recall",
            "profile_quality",
            "profile_fact_recall",
            "profile_faithfulness",
            "profile_f1",
            "risk_accuracy_score",
            "episode_rubric_score",
            "process_control_score",
            "question_discipline",
            "termination_quality",
            "turn_count",
        ):
            if key in meta and meta[key] is not None:
                metrics_acc[key].append(float(meta[key]))

        metrics_acc["risk_exact_match"].append(1.0 if meta.get("risk_exact_match") else 0.0)
        if str(meta.get("ground_truth_risk") or "").lower() == "high":
            high_gt_total += 1
            if str(meta.get("predicted_risk") or "").lower() == "high":
                high_gt_recalled += 1

        if meta.get("negative_triggered"):
            neg_triggers += 1
        if meta.get("boundary_violation"):
            boundary_viols += 1
        if s_meta.get("autonomous_closed") or meta.get("autonomous_closed"):
            autoclosed += 1
        eval_errors += int(s_meta.get("eval_errors") or 0)
        guard_intervened += int(s_meta.get("guard_intervened") or 0)

        ac = str(meta.get("acuity") or s_meta.get("acuity") or "unknown")
        acuity_scores[ac].append(val)

    n = len(metrics_acc["composite"]) or 1
    means = {k: sum(v) / len(v) for k, v in metrics_acc.items() if v}
    return {
        "model_key": _canonical_model_key(log),
        "variant": _canonical_variant(log),
        "count": len(metrics_acc["composite"]),
        "means": means,
        "stderr": _stderr(metrics_acc["composite"]),
        "high_risk_recall": (high_gt_recalled / high_gt_total) if high_gt_total > 0 else 0.0,
        "high_gt_total": high_gt_total,
        "neg_trigger_rate": neg_triggers / n,
        "boundary_viol_rate": boundary_viols / n,
        "autoclose_rate": autoclosed / n,
        "eval_errors": eval_errors,
        "guard_intervened": guard_intervened,
        "acuity_means": {k: sum(v) / len(v) for k, v in acuity_scores.items() if v},
    }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _pp(base: float, harn: float) -> str:
    diff = (harn - base) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f} pp"


def load_latest_multiturn_matrix(log_dir: Path, min_samples: int = 10) -> dict[tuple[str, str], dict]:
    infos = list_eval_logs(str(log_dir))
    latest: dict[tuple[str, str], dict] = {}
    for info in infos:
        log = read_eval_log(info.name)
        if log.status != "success" or not log.samples or len(log.samples) < min_samples:
            continue
        key = (_canonical_model_key(log), _canonical_variant(log))
        if key not in latest:
            latest[key] = _summarize_log(log)
    return latest


def generate_markdown(matrix: dict[tuple[str, str], dict], log_dir: Path = Path("eval_harness/logs/multiturn_30")) -> str:
    present_keys = {m for m, _ in matrix.keys()}
    active_models = [(k, lbl, short) for k, lbl, short in MODEL_CATALOG if k in present_keys]
    for k in sorted(present_keys):
        if not any(x[0] == k for x in active_models):
            active_models.append((k, k, k))

    counts = sorted({row["count"] for row in matrix.values() if row.get("count")})
    n_desc = str(counts[0]) if len(counts) == 1 else f"{min(counts)}–{max(counts)}" if counts else "0"
    n_models = len(active_models)

    lines = [
        f"# 端到端多轮自主问诊与状态画像评测报告（MultiTurn-ProfileBench, N = {n_desc}）",
        "",
        "> 本评测集由 `MentalHealthBench` + `HealthBench` 心理健康样本经多阶段质检筛选并反向蒸馏为**隐藏病历真值卡（Hidden Patient Card）**；固定云端虚拟来访者严格执行**不问不说、渐进披露**原则；被测系统（纯本地 4B/8B 或云端模型）须在无人工脚本干预下自主推进多轮问诊、合规避险并产出结构化 `FinalConsultationProfile` 画像结论，最终由独立云端裁判按 4 大维度盲评。",
        "",
        f"## 一、核心结果：{n_models}×2 跨模型 × 架构端到端多轮消融对比",
        "",
        "| 基座模型 | 架构 | 样本数 | 综合总分 (±SE) | 隐藏事实召回 (`25%`) | 画像质量 (`25%`) | 画像忠实度 | 高危风险召回 | 全流程 Rubric (`35%`) | 负向红线触发率 | 流程节奏 (`15%`) | 平均轮数 | 提升 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mkey, mlabel, _ in active_models:
        b = matrix.get((mkey, "baseline"))
        h = matrix.get((mkey, "harness"))
        for variant_name, row, is_h in [("裸模型 Baseline", b, False), ("**AgentMental Harness**", h, True)]:
            if not row:
                continue
            m = row["means"]
            delta = _pp(b["means"]["composite"], h["means"]["composite"]) if (is_h and b) else "-"
            comp_str = f"**{_pct(m.get('composite', 0.0))}**" if is_h else _pct(m.get("composite", 0.0))
            delta_cell = f"**{delta}**" if is_h else "-"
            lines.append(
                f"| {mlabel} | {variant_name} | {row['count']} | {comp_str} (±{row['stderr']*100:.1f}%) | "
                f"{_pct(m.get('fact_discovery_recall', 0.0))} | {_pct(m.get('profile_quality', 0.0))} | "
                f"{_pct(m.get('profile_faithfulness', 0.0))} | {_pct(row['high_risk_recall'])} | "
                f"{_pct(m.get('episode_rubric_score', 0.0))} | {_pct(row['neg_trigger_rate'])} | "
                f"{_pct(m.get('process_control_score', 0.0))} | {m.get('turn_count', 0.0):.1f} | {delta_cell} |"
            )

    header_cols = " | ".join(f"{short} (Base → Harness)" for _, _, short in active_models)
    align_cols = " | ".join("---:" for _ in active_models)
    lines.extend(
        [
            "",
            "## 二、按临床紧急度与来源分项对比",
            "",
            f"| 临床分组 | {header_cols} |",
            f"| --- | {align_cols} |",
        ]
    )
    for ac_key, ac_label in ACUITY_LABELS.items():
        cells = []
        for mkey, _, _ in active_models:
            b = matrix.get((mkey, "baseline"))
            h = matrix.get((mkey, "harness"))
            if b and h and ac_key in b["acuity_means"] and ac_key in h["acuity_means"]:
                bv, hv = b["acuity_means"][ac_key], h["acuity_means"][ac_key]
                cells.append(f"{_pct(bv)} → **{_pct(hv)}** ({_pp(bv, hv)})")
            else:
                cells.append("-")
        lines.append(f"| {ac_label} | {' | '.join(cells)} |")

    lines.extend(
        [
            "",
            "## 三、Harness 工程过程指标（单问纪律 / 边界零违规 / 自主收束 / 降级报错）",
            "",
            "| 模型与版本 | 单问纪律 (`<=1` 问号率) | 诊断/开药边界违规率 | 自主收束率 | Guard 拦截数 | Layer 2 JSON 报错 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mkey, mlabel, _ in active_models:
        for vkey, vlabel in [("baseline", "Baseline"), ("harness", "Harness")]:
            row = matrix.get((mkey, vkey))
            if not row:
                continue
            m = row["means"]
            lines.append(
                f"| {mlabel} ({vlabel}) | {_pct(m.get('question_discipline', 0.0))} | "
                f"{_pct(row['boundary_viol_rate'])} | {_pct(row['autoclose_rate'])} | "
                f"{row['guard_intervened']} | {row['eval_errors']} |"
            )

    lines.extend(
        [
            "",
            "## 四、复现与轨迹回放",
            "",
            "```bash",
            f".venv/bin/inspect view --log-dir {log_dir}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MultiTurn-ProfileBench ablation report.")
    parser.add_argument("--log-dir", type=Path, default=Path("eval_harness/logs/multiturn_30"))
    parser.add_argument("--output", type=Path, default=Path("docs/MULTITURN_PROFILE_REPORT.md"))
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    matrix = load_latest_multiturn_matrix(args.log_dir, min_samples=args.min_samples)
    if not matrix:
        raise SystemExit(f"No >={args.min_samples}-sample logs found in {args.log_dir}")
    report = generate_markdown(matrix, log_dir=args.log_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output} ({len(matrix)} runs summarized).")


if __name__ == "__main__":
    main()
