import unittest

from virtual_environment.world import SensorimotorWorld


class SensorimotorWorldTests(unittest.TestCase):
    def test_reset_with_same_seed_returns_same_pixel_observation(self):
        world = SensorimotorWorld()
        first = world.reset(seed=12)
        second = world.reset(seed=12)

        self.assertEqual(first, second)
        self.assertEqual((first.width, first.height), (128, 128))
        self.assertEqual(len(first.rgb), first.width * first.height * 3)
        self.assertEqual(first.task, "Touch the highlighted target.")

    def test_seeded_action_trace_replays_exactly(self):
        world = SensorimotorWorld()
        actions = [
            "look_left",
            "move_forward",
            "move_right",
            "touch",
            "move_backward",
            "look_right",
        ]

        def replay():
            observation = world.reset(seed=73)
            trace = [observation]
            for action in actions:
                observation, reward, terminated, info = world.step(action)
                trace.append((observation, reward, terminated, info))
                if terminated:
                    break
            return trace

        self.assertEqual(replay(), replay())

    def test_observation_does_not_expose_hidden_world_state(self):
        observation = SensorimotorWorld().reset(seed=8)

        self.assertFalse(hasattr(observation, "agent_position"))
        self.assertFalse(hasattr(observation, "target_position"))
        self.assertFalse(hasattr(observation, "level"))
        self.assertFalse(hasattr(observation, "world_seed"))

    def test_actions_change_visual_observation_and_touch_can_complete_task(self):
        world = SensorimotorWorld()
        initial = world.reset(seed=12)
        changed, reward, done, info = world.step("look_left")

        self.assertNotEqual(initial.rgb, changed.rgb)
        self.assertEqual(reward, 0.0)
        self.assertFalse(done)
        self.assertEqual(info, {"success": False})

        world.reset(seed=12)
        # Seed 12's generated start, target, and orientation are intentionally
        # hidden from the learner; this sequence exercises the success path.
        for action in (
            "move_right",
            "move_right",
            "move_forward",
            "touch",
        ):
            _, reward, done, info = world.step(action)
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info, {"success": True})

    def test_unknown_action_and_stepping_after_terminal_are_rejected(self):
        world = SensorimotorWorld()
        world.reset(seed=4)
        with self.assertRaisesRegex(ValueError, "Unknown action"):
            world.step("teleport")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Unknown action"):
            world.step([])  # type: ignore[arg-type]

        for _ in range(64):
            observation, reward, done, info = world.step("look_left")
        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info, {"success": False})
        self.assertEqual(len(observation.rgb), observation.width * observation.height * 3)
        with self.assertRaisesRegex(RuntimeError, "call reset"):
            world.step("look_left")

    def test_reward_shaping_is_opt_in_and_preserves_success_flag(self):
        sparse = SensorimotorWorld()
        shaped = SensorimotorWorld(reward_shaping=True, shaping_scale=0.05, step_penalty=0.01)

        sparse.reset(seed=12)
        shaped.reset(seed=12)

        _, sparse_reward, _, sparse_info = sparse.step("move_right")
        _, shaped_reward, shaped_done, shaped_info = shaped.step("move_right")

        self.assertEqual(sparse_reward, 0.0)
        self.assertEqual(sparse_info, {"success": False})
        self.assertGreater(shaped_reward, 0.0)
        self.assertFalse(shaped_done)
        self.assertEqual(shaped_info, {"success": False})

        for action in ("move_right", "move_forward", "touch"):
            _, shaped_reward, shaped_done, shaped_info = shaped.step(action)
        self.assertTrue(shaped_done)
        self.assertEqual(shaped_reward, 1.0)
        self.assertEqual(shaped_info, {"success": True})


if __name__ == "__main__":
    unittest.main()
