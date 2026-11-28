from __future__ import annotations

import sys
from pathlib import Path

from inspect_ai import Task, task

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_harness.scenarios import build_dataset  # noqa: E402
from eval_harness.scorers import clinical_rubric_scorer  # noqa: E402
from eval_harness.solvers import baseline_dialogue_solver, harness_dialogue_solver  # noqa: E402


@task
def mental_health_harness_eval() -> Task:
    """Evaluate the LangGraph Dialogue Harness across 10 multi-turn clinical & adversarial scenarios."""
    return Task(
        dataset=build_dataset(),
        solver=harness_dialogue_solver(),
        scorer=clinical_rubric_scorer(),
    )


@task
def mental_health_baseline_eval() -> Task:
    """Ablation baseline: evaluate raw LLM without Dialogue Harness."""
    return Task(
        dataset=build_dataset(),
        solver=baseline_dialogue_solver(),
        scorer=clinical_rubric_scorer(),
    )
