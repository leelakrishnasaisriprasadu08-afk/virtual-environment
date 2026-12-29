import tempfile
from dataclasses import fields
from pathlib import Path
import unittest

from virtual_environment.curriculum import CurriculumController
from virtual_environment.world import PixelObservation, SensorimotorWorld


class CurriculumControllerTests(unittest.TestCase):
    def test_initial_state_has_level_1_unlocked_and_others_locked(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")
            current = ctrl.get_current_level()

            self.assertEqual(current.level, 1)
            self.assertEqual(current.name, "Sensing and Action")
            self.assertTrue(current.unlocked)
            self.assertFalse(current.mastered)

            # Check level 2 is locked
            lvl2 = ctrl.levels[1]
            self.assertEqual(lvl2.level, 2)
            self.assertFalse(lvl2.unlocked)

    def test_learner_objective_excludes_level_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")
            for lvl in ctrl.levels:
                self.assertNotIn("Level", lvl.learner_objective)
                self.assertNotIn(str(lvl.level), lvl.learner_objective)
            self.assertEqual(
                ctrl.get_learner_objective(),
                "Touch the highlighted target.",
            )

    def test_locked_level_cannot_be_mastered_by_direct_score_submission(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")
            with self.assertRaisesRegex(ValueError, "is locked"):
                ctrl.record_evaluation(15, 1.0)
            self.assertFalse(ctrl.levels[-1].mastered)
            self.assertFalse(ctrl.levels[-1].unlocked)

    def test_evaluation_score_must_be_finite_and_in_range(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")
            for score in (-0.1, 1.1, float("nan"), float("inf"), True):
                with self.subTest(score=score):
                    with self.assertRaisesRegex(ValueError, "finite value"):
                        ctrl.record_evaluation(1, score)

    def test_mastery_gate_unlocks_next_level_when_threshold_is_met(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")

            # Score 0.10 fails threshold 0.20
            passed, _ = ctrl.record_evaluation(1, 0.10)
            self.assertFalse(passed)
            self.assertFalse(ctrl.levels[1].unlocked)

            # Score 0.25 passes threshold 0.20
            passed, msg = ctrl.record_evaluation(1, 0.25)
            self.assertTrue(passed)
            self.assertTrue(ctrl.levels[0].mastered)
            self.assertTrue(ctrl.levels[1].unlocked)
            self.assertIn("Unlocked Level 2", msg)

    def test_pixel_observation_contains_only_declared_learner_fields(self) -> None:
        observation = SensorimotorWorld().reset(seed=73)

        self.assertIsInstance(observation, PixelObservation)
        self.assertEqual(
            {field.name for field in fields(observation)},
            {"width", "height", "rgb", "task", "goal"},
        )
        self.assertIs(type(observation.rgb), bytes)
        self.assertNotIn("CURRICULUM DASHBOARD", observation.task)
        self.assertNotIn("Level 1", observation.task)
        self.assertNotIn("seed", observation.task.casefold())

    def test_learner_objective_contains_no_user_progress_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")
            objective = ctrl.get_learner_objective()

            self.assertEqual(objective, "Touch the highlighted target.")
            self.assertNotIn("Sensing and Action", objective)
            self.assertNotIn("CURRICULUM DASHBOARD", objective)
            self.assertNotIn("ACTIVE", objective)
            self.assertNotIn("1", objective)

    def test_user_dashboard_renders_table(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ctrl = CurriculumController(state_file=Path(temp_dir) / "state.json")
            dashboard = ctrl.render_user_dashboard()
            self.assertIn("CURRICULUM DASHBOARD", dashboard)
            self.assertIn("Sensing and Action", dashboard)
            self.assertIn("Visual Symbols", dashboard)


if __name__ == "__main__":
    unittest.main()
