import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from virtual_environment.ablation import run_goal_conditioning_ablation


class GoalConditioningAblationTests(unittest.TestCase):
    def test_conditions_share_seed_ranges_and_write_versioned_report(self) -> None:
        calls = []

        class FakeTrainer:
            def __init__(self, **kwargs):
                calls.append(kwargs)

            def train(self, **kwargs):
                self.train_kwargs = kwargs
                return SimpleNamespace(
                    final_train_success_rate=0.25,
                    final_eval_success_rate=0.5,
                    validation_seeds_range=(kwargs["eval_seed_start"], kwargs["eval_seed_start"] + kwargs["eval_episodes"] - 1),
                    eval_seeds_range=(kwargs["test_seed_start"], kwargs["test_seed_start"] + kwargs["eval_episodes"] - 1),
                    checkpoint_path="model.pt",
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("virtual_environment.ablation.WorldTrainer", FakeTrainer):
                report = run_goal_conditioning_ablation(
                    temp_dir,
                    episodes=4,
                    eval_interval=2,
                    eval_episodes=3,
                    train_seed_start=20,
                    eval_seed_start=100,
                    initialization_seed=9,
                )

            self.assertEqual(len(calls), 2)
            self.assertEqual([call["goal_conditioned"] for call in calls], [False, True])
            self.assertEqual(calls[0]["initialization_seed"], calls[1]["initialization_seed"])
            self.assertEqual(report["training_seed_range"], [21, 24])
            self.assertEqual(report["validation_seed_range"], [100, 102])
            self.assertEqual(report["evaluation_seed_range"], [103, 105])
            self.assertEqual(
                report["conditions"]["pixels_only"]["held_out_seed_range"],
                report["conditions"]["goal_conditioned"]["held_out_seed_range"],
            )
            self.assertEqual(
                report["conditions"]["goal_conditioned"]["held_out_seed_range"],
                [103, 105],
            )
            saved = json.loads(
                (Path(temp_dir) / "ablation_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["goal_schema_version"], "1.0")

    def test_invalid_experiment_sizes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            run_goal_conditioning_ablation("unused", episodes=0)


if __name__ == "__main__":
    unittest.main()
