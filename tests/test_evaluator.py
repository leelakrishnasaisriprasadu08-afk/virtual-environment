import tempfile
from pathlib import Path
import unittest

from virtual_environment.evaluator import ResearchEvaluator
from virtual_environment.learner import Learner
from virtual_environment.world import SensorimotorWorld


class EvaluatorTests(unittest.TestCase):
    def test_evaluator_generates_comparison_report_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a mock checkpoint
            learner = Learner(device="cpu")
            ckpt_path = Path(temp_dir) / "test_model.pt"
            learner.save_checkpoint(ckpt_path)

            evaluator = ResearchEvaluator(world=SensorimotorWorld())
            report = evaluator.evaluate_checkpoint(
                checkpoint_path=ckpt_path,
                test_seeds=range(501, 506),
                train_success_rate=0.20,
            )

            self.assertEqual(report.total_test_episodes, 5)
            self.assertIn("success_rate", report.random_baseline)
            self.assertIn("success_rate", report.scripted_baseline)
            self.assertIn("success_rate", report.learned_agent)

            md_path = Path(temp_dir) / "report.md"
            evaluator.save_markdown_report(report, md_path)
            self.assertTrue(md_path.exists())
            content = md_path.read_text(encoding="utf-8")
            self.assertIn("Thesis Research Evaluation", content)
            self.assertIn("Learned Neural Agent", content)


if __name__ == "__main__":
    unittest.main()
