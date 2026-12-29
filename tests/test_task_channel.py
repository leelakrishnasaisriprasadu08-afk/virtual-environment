import tempfile
from pathlib import Path
import unittest

from virtual_environment.curriculum import CurriculumController
from virtual_environment.task_channel import LearnerResponse, TeacherTask


class TeacherTaskTests(unittest.TestCase):
    def test_initial_task_contains_only_current_grounded_objective(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = CurriculumController(state_file=Path(temp_dir) / "state.json")

            task = controller.get_teacher_task()

            self.assertEqual(
                task,
                TeacherTask(
                    instruction="Touch the highlighted target.",
                    presentation="grounded",
                    response_kind="action",
                ),
            )
            self.assertEqual(
                set(task.__dataclass_fields__),
                {"instruction", "presentation", "response_kind"},
            )

    def test_text_channels_are_locked_until_level_3_mastery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = CurriculumController(state_file=Path(temp_dir) / "state.json")

            with self.assertRaisesRegex(ValueError, "Level 3 mastery"):
                controller.get_teacher_task(presentation="text")
            with self.assertRaisesRegex(ValueError, "Level 3 mastery"):
                controller.get_teacher_task(response_kind="text")

    def test_text_channels_unlock_after_level_3_mastery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = CurriculumController(state_file=Path(temp_dir) / "state.json")
            for level in (1, 2, 3):
                controller.record_evaluation(level, 1.0)

            task = controller.get_teacher_task(
                presentation="text",
                response_kind="text",
            )
            reply = LearnerResponse(text="I will look for the matching symbol.")

            task.validate_response(reply)
            self.assertEqual(task.instruction, controller.get_learner_objective())
            self.assertNotIn("Level", task.instruction)

    def test_response_must_match_task_channel(self) -> None:
        action_task = TeacherTask("Touch the highlighted target.", "grounded", "action")
        text_task = TeacherTask("Tell the character what you observed.", "text", "text")

        action_task.validate_response(LearnerResponse(action="touch"))
        text_task.validate_response(LearnerResponse(text="I saw a red object."))
        with self.assertRaisesRegex(ValueError, "action response"):
            action_task.validate_response(LearnerResponse(text="touch"))
        with self.assertRaisesRegex(ValueError, "text response"):
            text_task.validate_response(LearnerResponse(action="touch"))

    def test_invalid_or_ambiguous_messages_and_replies_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            TeacherTask("", "grounded", "action")
        with self.assertRaisesRegex(ValueError, "cannot require"):
            TeacherTask("Respond.", "grounded", "text")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            LearnerResponse()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            LearnerResponse(action="touch", text="done")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Unknown action"):
            LearnerResponse(action="teleport")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
