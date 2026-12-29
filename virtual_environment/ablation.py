"""Paired pixels-only versus goal-conditioned Level 2 experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .goals import GOAL_SCHEMA_VERSION
from .trainer import WorldTrainer
from .world import ACTION_SCHEMA_VERSION, OBSERVATION_SCHEMA_VERSION


def run_goal_conditioning_ablation(
    output_dir: str | Path,
    episodes: int = 100,
    eval_interval: int = 10,
    eval_episodes: int = 50,
    train_seed_start: int = 100,
    eval_seed_start: int = 1000,
    test_seed_start: int | None = None,
    initialization_seed: int = 7,
) -> dict[str, Any]:
    """Train and evaluate both input conditions on identical Level 2 seed ranges."""
    if episodes <= 0 or eval_interval <= 0 or eval_episodes <= 0:
        raise ValueError("Episodes, evaluation interval, and evaluation episodes must be positive.")
    if train_seed_start < 0 or eval_seed_start < 0 or initialization_seed < 0:
        raise ValueError("Experiment seeds must be non-negative.")
    if test_seed_start is None:
        test_seed_start = eval_seed_start + eval_episodes
    if test_seed_start < 0:
        raise ValueError("Test seed start must be non-negative.")

    root = Path(output_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    conditions: dict[str, dict[str, Any]] = {}

    for label, goal_conditioned in (
        ("pixels_only", False),
        ("goal_conditioned", True),
    ):
        trainer = WorldTrainer(
            level=2,
            checkpoint_dir=root / label,
            goal_conditioned=goal_conditioned,
            initialization_seed=initialization_seed,
        )
        manifest = trainer.train(
            episodes=episodes,
            eval_interval=eval_interval,
            eval_episodes=eval_episodes,
            train_seed_start=train_seed_start,
            eval_seed_start=eval_seed_start,
            test_seed_start=test_seed_start,
            verbose=False,
            record_curriculum=False,
        )
        conditions[label] = {
            "goal_conditioned": goal_conditioned,
            "final_train_success_rate": manifest.final_train_success_rate,
            "held_out_success_rate": manifest.final_eval_success_rate,
            "validation_seed_range": list(manifest.validation_seeds_range),
            "held_out_seed_range": list(manifest.eval_seeds_range),
            "checkpoint_path": manifest.checkpoint_path,
            "run_manifest_path": str((root / label / "run_manifest.json").resolve()),
        }

    report: dict[str, Any] = {
        "experiment": "pixels_only_vs_goal_conditioned",
        "level": 2,
        "goal_schema_version": GOAL_SCHEMA_VERSION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "initialization_seed": initialization_seed,
        "training_episodes": episodes,
        "training_seed_range": [train_seed_start + 1, train_seed_start + episodes],
        "validation_seed_range": [
            eval_seed_start,
            eval_seed_start + eval_episodes - 1,
        ],
        "evaluation_seed_range": [
            test_seed_start,
            test_seed_start + eval_episodes - 1,
        ],
        "conditions": conditions,
    }
    report_path = root / "ablation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    return report
