import unittest

from test_foundation_worlds import _walk_and_touch
from virtual_environment.intermediate_worlds import INTERMEDIATE_WORLD_SPECS
from virtual_environment.trainer import make_world_for_level


class IntermediateWorldsTests(unittest.TestCase):
    def test_all_levels_16_to_40_are_deterministic_and_private(self) -> None:
        self.assertEqual(len(INTERMEDIATE_WORLD_SPECS), 25)
        for level in range(16, 41):
            w1 = make_world_for_level(level)
            w2 = make_world_for_level(level)
            o1 = w1.reset(seed=21)
            o2 = w2.reset(seed=21)
            self.assertEqual(o1, o2)
            self.assertEqual((o1.width, o1.height), (128, 128))
            self.assertFalse(hasattr(o1, "target_position"))
            self.assertFalse(hasattr(o1, "agent_position"))

    def test_all_levels_16_to_40_are_solvable_and_share_one_model(self) -> None:
        for level in range(16, 41):
            world = make_world_for_level(level)
            world.reset(seed=13)
            # Shared-weight check: 1 loaded model serves all NPCs in this level
            self.assertEqual(world._hub.loaded_models(), ["template-v1"])
            if world._clue_npc_id and not world._stage_clue_done:
                _walk_and_touch(world, world._npc_positions[world._clue_npc_id])
                self.assertTrue(world._stage_clue_done)
            if world._switch_pos is not None and not world._switch_on:
                _walk_and_touch(world, world._switch_pos)
                self.assertTrue(world._switch_on)

            _, reward, done, info = _walk_and_touch(world, world._target_position)
            self.assertTrue(done, f"Level {level} did not terminate.")
            self.assertEqual(reward, 1.0, f"Level {level} did not award +1.0.")
            self.assertTrue(info["success"], f"Level {level} failed.")


if __name__ == "__main__":
    unittest.main()
