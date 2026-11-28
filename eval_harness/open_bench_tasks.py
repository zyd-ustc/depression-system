from __future__ import annotations

import json
import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_harness.open_bench_scorers import open_bench_rubric_scorer  # noqa: E402
from eval_harness.open_bench_solvers import open_bench_baseline_solver, open_bench_harness_solver  # noqa: E402

DEFAULT_DATASET_PATH = ROOT_DIR / "eval_harness" / "data" / "open_mental_health_100_zh.jsonl"


def load_open_bench_dataset(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> MemoryDataset:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Open benchmark dataset not found at {path}. Run eval_harness/build_open_bench_zh.py first."
        )
    samples: list[Sample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages_zh") or []
        last_user = messages[-1]["content"] if messages else ""
        samples.append(
            Sample(
                id=str(row["sample_id"]),
                input=last_user,
                metadata={
                    "source": row["source"],
                    "original_id": row["original_id"],
                    "acuity": row["acuity"],
                    "theme": row["theme"],
                    "user_profile": row["user_profile"],
                    "prior_context_zh": row.get("prior_context_zh") or "",
                    "messages_zh": messages,
                    "rubrics_zh": row.get("rubrics_zh") or [],
                },
            )
        )
    return MemoryDataset(samples=samples, name="open_mental_health_100_zh")


@task
def open_bench_baseline(
    dataset_path: str = str(DEFAULT_DATASET_PATH),
    judge_model: str = "openai-api/metto/deepseek-v4.1-flash",
    disable_thinking: bool = False,
) -> Task:
    """Evaluate raw baseline LLM on the 100-sample localized MentalHealthBench + HealthBench suite."""
    return Task(
        dataset=load_open_bench_dataset(dataset_path),
        solver=open_bench_baseline_solver(disable_thinking=disable_thinking),
        scorer=open_bench_rubric_scorer(judge_model=judge_model),
    )


@task
def open_bench_harness(
    dataset_path: str = str(DEFAULT_DATASET_PATH),
    base_url: str = "",
    api_key_env: str = "METTO_API_KEY",
    model_name: str = "deepseek-v4.1-flash",
    judge_model: str = "openai-api/metto/deepseek-v4.1-flash",
    disable_thinking: bool = False,
) -> Task:
    """Evaluate LangGraph Dialogue Harness on the 100-sample localized MentalHealthBench + HealthBench suite."""
    return Task(
        dataset=load_open_bench_dataset(dataset_path),
        solver=open_bench_harness_solver(
            base_url=base_url,
            api_key_env=api_key_env,
            model_name=model_name,
            disable_thinking=disable_thinking,
        ),
        scorer=open_bench_rubric_scorer(judge_model=judge_model),
    )
