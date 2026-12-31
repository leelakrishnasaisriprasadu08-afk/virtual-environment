import unittest

from test_foundation_worlds import _walk_and_touch
from virtual_environment.specialization_worlds import (
    TRACKS,
    list_tracks,
    stage_for_level,
)
from virtual_environment.trainer import make_world_for_level


class SpecializationWorldsTests(unittest.TestCase):
    def test_tracks_and_stages_cover_levels_41_to_100(self) -> None:
        self.assertEqual({t.track_id for t in list_tracks()}, {"agentic", "generative", "automation"})
        self.assertEqual(stage_for_level(41), "Schooling")
        self.assertEqual(stage_for_level(60), "College")
        self.assertEqual(stage_for_level(75), "University")
        self.assertEqual(stage_for_level(90), "Simulated Work")
        self.assertEqual(stage_for_level(100), "Capstone")
        with self.assertRaises(ValueError):
            make_world_for_level(50, track="unknown")

    def test_different_tracks_produce_distinct_tasks_for_same_level(self) -> None:
        tasks = {
            track_id: make_world_for_level(75, track=track_id).reset(seed=9).task
            for track_id in TRACKS
        }
        self.assertEqual(len(set(tasks.values())), 3)

    def test_representative_levels_across_all_tracks_are_solvable(self) -> None:
        for track_id in TRACKS:
            for level in (41, 56, 71, 86, 100):
                world = make_world_for_level(level, track=track_id)
                obs = world.reset(seed=15)
                self.assertEqual((obs.width, obs.height), (128, 128))
                self.assertEqual(world._hub.loaded_models(), ["template-v1"])

                _walk_and_touch(world, world._npc_positions[world._clue_npc_id])
                if world._switch_pos is not None and not world._switch_on:
                    _walk_and_touch(world, world._switch_pos)
                _, reward, done, info = _walk_and_touch(world, world._target_position)
                self.assertTrue(done)
                self.assertEqual(reward, 1.0)
                self.assertTrue(info["success"])


if __name__ == "__main__":
    unittest.main()
