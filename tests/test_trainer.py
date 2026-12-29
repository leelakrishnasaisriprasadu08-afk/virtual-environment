import tempfile
from pathlib import Path
import unittest

from virtual_environment.trainer import WorldTrainer
from virtual_environment.world import SensorimotorWorld


class TrainerTests(unittest.TestCase):
    def test_world_trainer_executes_loop_and_outputs_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = WorldTrainer(
                world=SensorimotorWorld(),
                checkpoint_dir=temp_dir,
            )
            manifest = trainer.train(
                episodes=3,
                eval_interval=2,
                eval_episodes=2,
                verbose=False,
            )

            self.assertEqual(manifest.total_episodes, 3)
            self.assertGreater(manifest.total_steps, 0)
            self.assertFalse(manifest.goal_conditioned)
            self.assertEqual(manifest.goal_schema_version, "1.0")
            self.assertEqual(manifest.validation_seeds_range, (1000, 1001))
            self.assertEqual(manifest.eval_seeds_range, (1002, 1003))
            self.assertTrue(Path(manifest.checkpoint_path).exists())

            manifest_file = Path(temp_dir) / "run_manifest.json"
            self.assertTrue(manifest_file.exists())
            self.assertEqual(len(manifest.history), 3)


if __name__ == "__main__":
    unittest.main()
