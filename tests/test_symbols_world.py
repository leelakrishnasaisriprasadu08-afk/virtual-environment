import unittest

from virtual_environment.goals import GOAL_SCHEMA_VERSION, GoalID
from virtual_environment.symbols_world import (
    SymbolWorld,
    _CELL_SIZE,
    _GLYPHS,
    _SYMBOL_COLOR,
)


class SymbolWorldTests(unittest.TestCase):
    def test_reset_is_deterministic_and_task_names_target_symbol(self) -> None:
        world = SymbolWorld()
        first = world.reset(seed=42)
        second = world.reset(seed=42)

        self.assertEqual(first, second)
        self.assertEqual((first.width, first.height), (128, 128))
        self.assertIn("Touch symbol", first.task)
        expected_goal = (
            GoalID.SYMBOL_A
            if first.task.endswith("A.")
            else GoalID.SYMBOL_B
        )
        self.assertEqual(first.goal.goal_id, expected_goal)
        self.assertEqual(GOAL_SCHEMA_VERSION, "1.0")

    def test_symbol_identity_is_not_encoded_by_color(self) -> None:
        world = SymbolWorld()
        observation = world.reset(seed=42)

        for symbol, (cell_x, cell_y) in world._symbol_positions.items():
            lit_pixels = [
                (cell_x * _CELL_SIZE + 5 + column, cell_y * _CELL_SIZE + 4 + row)
                for row, glyph_row in enumerate(_GLYPHS[symbol])
                for column, lit in enumerate(glyph_row)
                if lit
            ]
            for x, y in lit_pixels:
                offset = (y * observation.width + x) * 3
                self.assertEqual(
                    observation.rgb[offset : offset + 3],
                    bytes(_SYMBOL_COLOR),
                )

    def test_observation_omits_internal_positions(self) -> None:
        obs = SymbolWorld().reset(seed=10)
        self.assertFalse(hasattr(obs, "agent_position"))
        self.assertFalse(hasattr(obs, "symbol_positions"))
        self.assertFalse(hasattr(obs, "target_symbol"))

    def test_touching_correct_symbol_awards_positive_reward(self) -> None:
        world = SymbolWorld()
        world.reset(seed=42)

        # In seed 42, target is determined by random seed
        target_pos = world._symbol_positions[world._target_symbol]
        world._agent_position = (target_pos[0], target_pos[1] + 1)
        world._orientation = 0  # Facing up towards target

        _, reward, done, info = world.step("touch")
        self.assertTrue(done)
        self.assertEqual(reward, 1.0)
        self.assertTrue(info["success"])

    def test_touching_distractor_symbol_penalizes(self) -> None:
        world = SymbolWorld()
        world.reset(seed=42)

        distractor_sym = "B" if world._target_symbol == "A" else "A"
        distractor_pos = world._symbol_positions[distractor_sym]
        world._agent_position = (distractor_pos[0], distractor_pos[1] + 1)
        world._orientation = 0  # Facing up towards distractor

        _, reward, done, info = world.step("touch")
        self.assertTrue(done)
        self.assertEqual(reward, -0.5)
        self.assertFalse(info["success"])


if __name__ == "__main__":
    unittest.main()
