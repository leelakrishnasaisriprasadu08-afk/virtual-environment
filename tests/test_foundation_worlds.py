import unittest

from virtual_environment.foundation_worlds import FOUNDATION_WORLD_CLASSES
from virtual_environment.trainer import make_world_for_level
from virtual_environment.world import _DIRECTIONS


def _walk_and_touch(world, goal_pos: tuple[int, int]):
    """Test helper: navigates straight to goal_pos around simple walls."""
    from collections import deque

    start = world._agent_position
    queue = deque([(start, [])])
    seen = {start}
    path = None
    while queue:
        pos, steps = queue.popleft()
        for d_idx, (dx, dy) in enumerate(_DIRECTIONS):
            adj = (pos[0] + dx, pos[1] + dy)
            if adj == goal_pos:
                path = (steps, d_idx)
                break
            if 0 <= adj[0] < 8 and 0 <= adj[1] < 8 and adj not in world._walls and adj not in seen:
                seen.add(adj)
                queue.append((adj, steps + [adj]))
        if path is not None:
            break
    assert path is not None, f"No path from {start} to {goal_pos}"
    cells, face_dir = path
    cur = start
    obs = None
    for nxt in cells:
        delta = (nxt[0] - cur[0], nxt[1] - cur[1])
        want_dir = _DIRECTIONS.index(delta)
        while world._orientation != want_dir:
            obs, _, _, _ = world.step("look_right")
        obs, _, _, _ = world.step("move_forward")
        cur = nxt
    while world._orientation != face_dir:
        obs, _, _, _ = world.step("look_right")
    return world.step("touch")


class FoundationWorldsTests(unittest.TestCase):
    def test_all_levels_4_to_15_are_deterministic_and_private(self) -> None:
        for level in range(4, 16):
            w1 = make_world_for_level(level)
            w2 = make_world_for_level(level)
            o1 = w1.reset(seed=17)
            o2 = w2.reset(seed=17)
            self.assertEqual(o1, o2)
            self.assertEqual((o1.width, o1.height), (128, 128))
            self.assertEqual(len(o1.rgb), 128 * 128 * 3)
            self.assertFalse(hasattr(o1, "target_position"))
            self.assertFalse(hasattr(o1, "agent_position"))

    def test_all_levels_4_to_15_are_solvable(self) -> None:
        for level in range(4, 16):
            world = FOUNDATION_WORLD_CLASSES[level]()
            world.reset(seed=11)
            if level == 5:
                _walk_and_touch(world, world._npc_pos)
                self.assertTrue(world._asked)
            elif level == 8:
                _walk_and_touch(world, world._switch_pos)
                self.assertTrue(world._switch_on)
            elif level == 9:
                # Cue visible initially, hidden after 3 steps
                cue_obs = world._observation()
                world.step("look_left")
                world.step("look_left")
                world.step("look_left")
                hidden_obs = world._observation()
                self.assertNotEqual(cue_obs.rgb, hidden_obs.rgb)
            elif level == 10:
                _walk_and_touch(world, world._key_pos)
                _walk_and_touch(world, world._switch_pos)
                self.assertEqual(world._stage, 2)
            elif level == 11:
                _walk_and_touch(world, world._scout_pos)
                self.assertTrue(world._revealed)
            elif level == 12:
                _walk_and_touch(world, world._host_pos)
                self.assertTrue(world._greeted)
            elif level == 13:
                _walk_and_touch(world, world._partner_pos)
                _walk_and_touch(world, world._switch_pos)
                self.assertTrue(world._partner_ready and world._agent_switch)
            elif level == 14:
                _walk_and_touch(world, world._switch_pos)
                self.assertTrue(world._switch_on)
            elif level == 15:
                _walk_and_touch(world, world._guide_pos)
                _walk_and_touch(world, world._key_pos)
                _walk_and_touch(world, world._switch_pos)
                self.assertEqual(world._stage, 3)

            _, reward, done, info = _walk_and_touch(world, world._target_position)
            self.assertTrue(done, f"Level {level} did not terminate on target touch.")
            self.assertEqual(reward, 1.0, f"Level {level} did not award +1.0.")
            self.assertTrue(info["success"], f"Level {level} info['success'] was False.")


if __name__ == "__main__":
    unittest.main()
