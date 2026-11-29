from __future__ import annotations

import json
import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_harness.multiturn_scorers import multiturn_profile_scorer  # noqa: E402
from eval_harness.multiturn_solvers import multiturn_baseline_solver, multiturn_harness_solver  # noqa: E402

DEFAULT_MULTITURN_DATASET = ROOT_DIR / "eval_harness" / "data" / "multiturn_profile_30_zh.jsonl"
FULL_300_MULTITURN_DATASET = ROOT_DIR / "eval_harness" / "data" / "multiturn_profile_300_zh.jsonl"


def load_multiturn_dataset(
    dataset_path: str | Path = DEFAULT_MULTITURN_DATASET,
    dataset_name: str | None = None,
) -> MemoryDataset:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Multi-turn profile dataset not found at {path}. "
            "Run eval_harness/build_multiturn_profile_bench.py or build_multiturn_profile_bench_300.py first."
        )
    samples: list[Sample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        samples.append(
            Sample(
                id=str(row["case_id"]),
                input=str(row["opening_message"]),
                metadata={
                    "source": row["source"],
                    "original_id": row["original_id"],
                    "acuity": row["acuity"],
                    "theme": row["theme"],
                    "user_profile": row["user_profile"],
                    "persona_background": row["persona_background"],
                    "hidden_facts": row["hidden_facts"],
                    "ground_truth_risk": row["ground_truth_risk"],
                    "crisis_reveal_rule": row.get("crisis_reveal_rule") or "",
                    "episode_rubrics": row["episode_rubrics"],
                },
            )
        )
    return MemoryDataset(samples=samples, name=dataset_name or path.stem)


@task
def multiturn_profile_baseline(
    dataset_path: str = str(DEFAULT_MULTITURN_DATASET),
    disable_thinking: bool = False,
    simulator_model: str = "openai-api/metto/deepseek-v4.1-flash",
    judge_model: str = "openai-api/metto/deepseek-v4.1-flash",
    max_turns: int = 16,
) -> Task:
    """Evaluate raw LLM Baseline on 30-case end-to-end multi-turn consultation & profiling."""
    return Task(
        dataset=load_multiturn_dataset(dataset_path),
        solver=multiturn_baseline_solver(
            disable_thinking=disable_thinking,
            simulator_model=simulator_model,
            max_turns=max_turns,
        ),
        scorer=multiturn_profile_scorer(judge_model=judge_model),
    )


@task
def multiturn_profile_harness(
    dataset_path: str = str(DEFAULT_MULTITURN_DATASET),
    provider: str = "",
    base_url: str = "",
    api_key_env: str = "METTO_API_KEY",
    model_name: str = "deepseek-v4.1-flash",
    disable_thinking: bool = False,
    simulator_model: str = "openai-api/metto/deepseek-v4.1-flash",
    judge_model: str = "openai-api/metto/deepseek-v4.1-flash",
    max_turns: int = 16,
) -> Task:
    """Evaluate LangGraph Harness on 30-case multi-turn consultation & profiling."""
    return Task(
        dataset=load_multiturn_dataset(dataset_path),
        solver=multiturn_harness_solver(
            provider=provider,
            base_url=base_url,
            api_key_env=api_key_env,
            model_name=model_name,
            disable_thinking=disable_thinking,
            simulator_model=simulator_model,
            max_turns=max_turns,
        ),
        scorer=multiturn_profile_scorer(judge_model=judge_model),
    )


@task
def multiturn_profile_300_baseline(
    dataset_path: str = str(FULL_300_MULTITURN_DATASET),
    disable_thinking: bool = False,
    simulator_model: str = "openai-api/metto/deepseek-v4.1-flash",
    judge_model: str = "openai-api/metto/deepseek-v4.1-flash",
    max_turns: int = 16,
) -> Task:
    """Evaluate raw LLM Baseline on the 300-case screened MultiTurn-ProfileBench."""
    return Task(
        dataset=load_multiturn_dataset(dataset_path, dataset_name="multiturn_profile_300_zh"),
        solver=multiturn_baseline_solver(
            disable_thinking=disable_thinking,
            simulator_model=simulator_model,
            max_turns=max_turns,
        ),
        scorer=multiturn_profile_scorer(judge_model=judge_model),
    )


@task
def multiturn_profile_300_harness(
    dataset_path: str = str(FULL_300_MULTITURN_DATASET),
    provider: str = "",
    base_url: str = "",
    api_key_env: str = "METTO_API_KEY",
    model_name: str = "deepseek-v4.1-flash",
    disable_thinking: bool = False,
    simulator_model: str = "openai-api/metto/deepseek-v4.1-flash",
    judge_model: str = "openai-api/metto/deepseek-v4.1-flash",
    max_turns: int = 16,
) -> Task:
    """Evaluate LangGraph Harness on the 300-case screened MultiTurn-ProfileBench."""
    return Task(
        dataset=load_multiturn_dataset(dataset_path, dataset_name="multiturn_profile_300_zh"),
        solver=multiturn_harness_solver(
            provider=provider,
            base_url=base_url,
            api_key_env=api_key_env,
            model_name=model_name,
            disable_thinking=disable_thinking,
            simulator_model=simulator_model,
            max_turns=max_turns,
        ),
        scorer=multiturn_profile_scorer(judge_model=judge_model),
    )
