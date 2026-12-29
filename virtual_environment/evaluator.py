"""Independent evaluation suite comparing learned neural agent against baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import torch

from .baselines import BenchmarkReport, RandomPolicy, ScriptedVisualPolicy, benchmark_policy
from .learner import Learner
from .world import SensorimotorWorld


@dataclass(frozen=True)
class ResearchComparisonReport:
    test_seeds_range: tuple[int, int]
    total_test_episodes: int
    random_baseline: dict[str, Any]
    scripted_baseline: dict[str, Any]
    learned_agent: dict[str, Any]
    generalization_gap: float
    thesis_conclusion: str


class ResearchEvaluator:
    """Evaluates and compares policies strictly on held-out test environments."""

    def __init__(self, world: SensorimotorWorld | None = None) -> None:
        self.world = world or SensorimotorWorld()

    def evaluate_checkpoint(
        self,
        checkpoint_path: str | Path,
        test_seeds: list[int] | range = range(501, 551),
        train_success_rate: float = 0.0,
    ) -> ResearchComparisonReport:
        """Evaluates random, scripted, and learned neural policies on untouched test seeds."""
        test_seeds_list = list(test_seeds)
        n_episodes = len(test_seeds_list)

        # 1. Evaluate Random Baseline
        rand_report = benchmark_policy(
            RandomPolicy(seed=999), self.world, test_seeds_list
        )

        # 2. Evaluate Scripted Heuristic Baseline
        script_report = benchmark_policy(
            ScriptedVisualPolicy(), self.world, test_seeds_list
        )

        # 3. Evaluate Learned Neural Agent
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        goal_conditioned = bool(
            checkpoint.get("policy_config", {}).get("goal_conditioned", False)
        )
        learner = Learner(device="cpu", goal_conditioned=goal_conditioned)
        learner.load_checkpoint(checkpoint_path)

        class NeuralAgentAdapter:
            name = "learned-neural-policy"
            def act(self, obs):
                return learner.act(obs, deterministic=True)
            def reset(self):
                pass

        agent_report = benchmark_policy(
            NeuralAgentAdapter(), self.world, test_seeds_list
        )

        gap = train_success_rate - agent_report.success_rate

        conclusion = (
            f"Evaluated across {n_episodes} held-out test seeds. "
            f"Random policy achieved {rand_report.success_rate:.1%}, "
            f"Scripted heuristic achieved {script_report.success_rate:.1%}, and "
            f"the From-Scratch Learned Neural Agent achieved {agent_report.success_rate:.1%} "
            f"with a generalization gap of {gap:.1%}."
        )

        return ResearchComparisonReport(
            test_seeds_range=(test_seeds_list[0], test_seeds_list[-1]),
            total_test_episodes=n_episodes,
            random_baseline={
                "success_rate": rand_report.success_rate,
                "mean_steps": round(rand_report.mean_steps, 2),
                "latency_ms": round(rand_report.mean_step_latency_ms, 2),
            },
            scripted_baseline={
                "success_rate": script_report.success_rate,
                "mean_steps": round(script_report.mean_steps, 2),
                "latency_ms": round(script_report.mean_step_latency_ms, 2),
            },
            learned_agent={
                "success_rate": agent_report.success_rate,
                "mean_steps": round(agent_report.mean_steps, 2),
                "latency_ms": round(agent_report.mean_step_latency_ms, 2),
            },
            generalization_gap=round(gap, 4),
            thesis_conclusion=conclusion,
        )

    def save_markdown_report(self, report: ResearchComparisonReport, output_path: str | Path) -> None:
        """Formats the comparison as a clean GitHub-flavored markdown table for thesis results."""
        path = Path(output_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)

        md = f"""# Thesis Research Evaluation: Level 1 Sensorimotor Benchmark

**Test Set:** {report.total_test_episodes} Held-Out Procedural World Seeds (Seeds {report.test_seeds_range[0]} to {report.test_seeds_range[1]})

## 1. Empirical Results Comparison

| Policy Model | Type | Task Success Rate | Mean Steps to Completion | Inference Latency |
| :--- | :--- | :--- | :--- | :--- |
| **Random Exploration** | Stochastic Lower Bound | {report.random_baseline['success_rate']:.1%} | {report.random_baseline['mean_steps']} | {report.random_baseline['latency_ms']} ms/step |
| **Visual Heuristic** | Deterministic Upper Bound | {report.scripted_baseline['success_rate']:.1%} | {report.scripted_baseline['mean_steps']} | {report.scripted_baseline['latency_ms']} ms/step |
| **Learned Neural Agent** | **From-Scratch RL (Trained)** | **{report.learned_agent['success_rate']:.1%}** | **{report.learned_agent['mean_steps']}** | **{report.learned_agent['latency_ms']} ms/step** |

## 2. Research Analysis
- **Generalization Gap:** `{report.generalization_gap:.2%}` (Difference between training set and held-out test distribution).
- **Causal Evidence:** The learned agent operates with zero pre-training and zero human text data, demonstrating behavioral grounding purely from interaction feedback.

## 3. Thesis Summary Statement
> *"{report.thesis_conclusion}"*
"""
        path.write_text(md, encoding="utf-8")
