import importlib.util
import tempfile
from pathlib import Path
import unittest

from virtual_environment.export import export_model_package
from virtual_environment.learner import Learner
from virtual_environment.world import SensorimotorWorld, _ACTIONS


class ExportTests(unittest.TestCase):
    def test_export_creates_self_contained_package_with_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            ckpt_path = temp_path / "model.pt"

            learner = Learner(device="cpu")
            learner.save_checkpoint(ckpt_path)

            export_dir = temp_path / "package"
            manifest = export_model_package(
                checkpoint_path=ckpt_path,
                output_dir=export_dir,
                evaluation_report={"success_rate": 0.85},
            )

            self.assertTrue((export_dir / "model.pt").exists())
            self.assertTrue((export_dir / "manifest.json").exists())
            self.assertTrue((export_dir / "inference.py").exists())
            self.assertTrue((export_dir / "Dockerfile").exists())
            self.assertTrue((export_dir / "README.md").exists())

            self.assertEqual(manifest["model_name"], "SensorimotorPixelPolicy")
            self.assertEqual(len(manifest["checkpoint_sha256"]), 64)  # SHA-256 hex string
            self.assertEqual(
                manifest["input_contract"]["goal"]["schema_version"],
                "1.0",
            )

    def test_goal_conditioned_export_runtime_requires_and_uses_goal_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            checkpoint_path = temp_path / "goal-model.pt"
            learner = Learner(goal_conditioned=True, device="cpu")
            learner.save_checkpoint(checkpoint_path)

            export_dir = temp_path / "package"
            manifest = export_model_package(checkpoint_path, export_dir)
            spec = importlib.util.spec_from_file_location(
                "exported_inference", export_dir / "inference.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.load_model(str(export_dir / "model.pt"))
            observation = SensorimotorWorld().reset(seed=1)

            with self.assertRaisesRegex(ValueError, "requires goal_id"):
                module.predict_action(model, observation.rgb)
            action = module.predict_action(
                model,
                observation.rgb,
                goal_id="highlighted_target",
            )

            self.assertTrue(manifest["goal_conditioned"])
            self.assertIn(action, _ACTIONS)


if __name__ == "__main__":
    unittest.main()
