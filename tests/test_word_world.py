import unittest

from virtual_environment.word_formation_world import WordWorld


class WordWorldTests(unittest.TestCase):
    def test_reset_is_deterministic_and_task_declares_sequence(self) -> None:
        world = WordWorld()
        first = world.reset(seed=17)
        second = world.reset(seed=17)

        self.assertEqual(first, second)
        self.assertEqual((first.width, first.height), (128, 128))
        self.assertTrue(first.task.startswith("Spell "))

    def test_observation_omits_internal_positions_and_step_index(self) -> None:
        obs = WordWorld().reset(seed=5)
        self.assertFalse(hasattr(obs, "agent_position"))
        self.assertFalse(hasattr(obs, "symbol_positions"))
        self.assertFalse(hasattr(obs, "target_sequence"))
        self.assertFalse(hasattr(obs, "sequence_index"))

    def test_touching_in_correct_sequence_completes_task(self) -> None:
        world = WordWorld()
        world.reset(seed=17)

        first_sym = world._target_sequence[0]
        second_sym = world._target_sequence[1]

        # 1. Place agent facing first symbol and touch
        first_pos = world._symbol_positions[first_sym]
        world._agent_position = (first_pos[0], first_pos[1] + 1)
        world._orientation = 0  # Facing up
        _, reward1, done1, info1 = world.step("touch")

        self.assertFalse(done1)
        self.assertEqual(reward1, 0.2)
        self.assertEqual(world._sequence_index, 1)

        # 2. Place agent facing second symbol and touch
        second_pos = world._symbol_positions[second_sym]
        world._agent_position = (second_pos[0], second_pos[1] + 1)
        world._orientation = 0  # Facing up
        _, reward2, done2, info2 = world.step("touch")

        self.assertTrue(done2)
        self.assertEqual(reward2, 1.0)
        self.assertTrue(info2["success"])

    def test_touching_out_of_order_penalizes_and_terminates(self) -> None:
        world = WordWorld()
        world.reset(seed=17)

        # Intentionally touch the second symbol first
        wrong_sym = world._target_sequence[1]
        wrong_pos = world._symbol_positions[wrong_sym]
        world._agent_position = (wrong_pos[0], wrong_pos[1] + 1)
        world._orientation = 0

        _, reward, done, info = world.step("touch")
        self.assertTrue(done)
        self.assertEqual(reward, -0.5)
        self.assertFalse(info["success"])


if __name__ == "__main__":
    unittest.main()
