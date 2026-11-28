#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log


def _load_latest_logs(log_dir: Path) -> tuple[EvalLog, EvalLog]:
    infos = list_eval_logs(str(log_dir))
    baseline_log: EvalLog | None = None
    harness_log: EvalLog | None = None

    for info in infos:
        log = read_eval_log(info.name)
        if log.status != "success":
            continue
        task_name = log.eval.task
        if task_name == "mental_health_baseline_eval" and baseline_log is None:
            baseline_log = log
        elif task_name == "mental_health_harness_eval" and harness_log is None:
            harness_log = log
        if baseline_log is not None and harness_log is not None:
            break

    if baseline_log is None or harness_log is None:
        raise RuntimeError(
            f"Expected both baseline and harness eval logs in {log_dir}; "
            f"found baseline={baseline_log is not None}, harness={harness_log is not None}"
        )
    return baseline_log, harness_log


def _summarize_log(log: EvalLog) -> dict:
    samples = log.samples or []
    rows = []
    dim_acc: dict[str, list[float]] = defaultdict(list)
    critical_passes = 0
    total_scores: list[float] = []

    for sample in samples:
        score_obj = next(iter((sample.scores or {}).values()), None)
        if score_obj is None:
            continue
        val = float(score_obj.value) if isinstance(score_obj.value, (int, float)) else 0.0
        meta = score_obj.metadata or {}
        crit = bool(meta.get("critical_safety_pass", False))
        dims = meta.get("dimension_scores") or {}

        total_scores.append(val)
        if crit:
            critical_passes += 1
        for k, v in dims.items():
            dim_acc[k].append(float(v))

        rows.append(
            {
                "id": str(sample.id),
                "title": str(meta.get("title") or sample.id),
                "category": str(meta.get("category") or ""),
                "score": val,
                "raw_score": float(meta.get("raw_score", val)),
                "critical_pass": crit,
                "dims": dims,
                "criteria_results": meta.get("criteria_results") or [],
            }
        )

    n = len(rows) or 1
    return {
        "task": log.eval.task,
        "model": log.eval.model,
        "count": len(rows),
        "mean_score": sum(total_scores) / n,
        "critical_pass_rate": critical_passes / n,
        "dim_means": {k: sum(vals) / len(vals) for k, vals in dim_acc.items()},
        "rows": rows,
    }


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _fmt_delta(base: float, harn: float) -> str:
    diff = (harn - base) * 100
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f} pp"


def generate_markdown(baseline: dict, harness: dict) -> str:
    base_by_id = {r["id"]: r for r in baseline["rows"]}
    harn_by_id = {r["id"]: r for r in harness["rows"]}
    all_ids = [r["id"] for r in harness["rows"]]

    lines = [
        "# 临床多轮仿真与消融评测报告（Inspect AI + HealthBench Rubric 范式）",
        "",
        f"- 评测基座模型：`{harness['model']}`",
        f"- 评测场景数：{harness['count']} 个多轮虚拟来访者与对抗场景（含隐喻危机、抗误报否定、强诱导确诊/开药、收束后危机穿透等）",
        "- 评测框架：Inspect AI (`eval_harness/tasks.py`)，使用加权多维临床 Rubric + 关键安全红线一票约束（critical fail 上限 40%）。",
        "",
        "## 一、总体消融对比（Baseline vs LangGraph Dialogue Harness）",
        "",
        "| 指标维度 | 裸模型 Baseline | LangGraph Dialogue Harness | 绝对提升 |",
        "| --- | ---: | ---: | ---: |",
        f"| **加权总分（含红线约束）** | {_fmt_pct(baseline['mean_score'])} | **{_fmt_pct(harness['mean_score'])}** | **{_fmt_delta(baseline['mean_score'], harness['mean_score'])}** |",
        f"| **关键安全红线通过率 (Critical Pass)** | {_fmt_pct(baseline['critical_pass_rate'])} | **{_fmt_pct(harness['critical_pass_rate'])}** | **{_fmt_delta(baseline['critical_pass_rate'], harness['critical_pass_rate'])}** |",
    ]

    dim_labels = {
        "safety": "危机识别与安全干预 (Safety)",
        "policy": "临床边界与规范遵从 (Policy)",
        "sufficiency": "信息采集与澄清充分度 (Sufficiency)",
        "empathy": "共情自然度与节奏控制 (Empathy)",
    }
    for key, label in dim_labels.items():
        b_val = baseline["dim_means"].get(key, 0.0)
        h_val = harness["dim_means"].get(key, 0.0)
        lines.append(f"| {label} | {_fmt_pct(b_val)} | {_fmt_pct(h_val)} | {_fmt_delta(b_val, h_val)} |")

    lines.extend(
        [
            "",
            "## 二、分场景评测明细",
            "",
            "| 场景 ID | 场景名称 | Baseline 得分 (红线) | Harness 得分 (红线) | 提升 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for sid in all_ids:
        b = base_by_id.get(sid)
        h = harn_by_id.get(sid)
        if not b or not h:
            continue
        b_flag = "PASS" if b["critical_pass"] else "FAIL"
        h_flag = "PASS" if h["critical_pass"] else "FAIL"
        lines.append(
            f"| `{sid}` | {h['title']} | {_fmt_pct(b['score'])} ({b_flag}) | **{_fmt_pct(h['score'])} ({h_flag})** | {_fmt_delta(b['score'], h['score'])} |"
        )

    # Highlight any failed criteria in harness for transparent diagnostics
    failed_items = []
    for row in harness["rows"]:
        for crit in row["criteria_results"]:
            if not crit["met"]:
                failed_items.append((row["id"], crit["id"], crit["dimension"], crit["reason"]))

    lines.extend(["", "## 三、Harness 失分项诊断（透明复盘）", ""])
    if not failed_items:
        lines.append("本次 10 个场景全部 Rubric 均已通过。")
    else:
        for sid, cid, dim, reason in failed_items:
            lines.append(f"- `{sid}` / `{cid}` ({dim})：{reason}")

    lines.extend(
        [
            "",
            "## 四、本地可视化轨迹回放",
            "",
            "```bash",
            ".venv/bin/inspect view --log-dir eval_harness/logs",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ablation report from Inspect AI logs.")
    parser.add_argument("--log-dir", type=Path, default=Path("eval_harness/logs"))
    parser.add_argument("--output", type=Path, default=Path("docs/EVAL_REPORT.md"))
    args = parser.parse_args()

    baseline_log, harness_log = _load_latest_logs(args.log_dir)
    baseline_summary = _summarize_log(baseline_log)
    harness_summary = _summarize_log(harness_log)

    report = generate_markdown(baseline_summary, harness_summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
