import tempfile
from pathlib import Path
import unittest
import torch

from virtual_environment.learner import Learner
from virtual_environment.goals import GoalID, GoalSpec
from virtual_environment.world import SensorimotorWorld, _ACTIONS


class LearnerPackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world = SensorimotorWorld()
        self.learner = Learner(learning_rate=1e-3, device="cpu")

    def test_learner_act_returns_valid_action_from_pixel_observation(self) -> None:
        obs = self.world.reset(seed=7)
        action = self.learner.act(obs, record=True)

        self.assertIn(action, _ACTIONS)
        self.assertEqual(len(self.learner.current_trajectory), 1)

    def test_learner_weights_demonstrably_update_on_interaction_experience(self) -> None:
        # Clone initial weights of first convolutional layer
        first_conv = self.learner.network.features[0]
        initial_weights = first_conv.weight.clone().detach()

        # Run an episode and collect trajectory
        obs = self.world.reset(seed=12)
        done = False
        while not done:
            action = self.learner.act(obs, record=True)
            obs, reward, done, _ = self.world.step(action)
            self.learner.record_feedback(reward, done)

        # Execute backpropagation update
        metrics = self.learner.update()

        self.assertIn("total_loss", metrics)
        self.assertIn("policy_loss", metrics)
        self.assertIn("value_loss", metrics)

        # Prove that network weights changed after backprop
        updated_weights = first_conv.weight.detach()
        weight_diff = torch.norm(updated_weights - initial_weights).item()
        self.assertGreater(weight_diff, 0.0, "Weights must demonstrably change after gradient update.")

    def test_checkpoint_saving_and_reloading(self) -> None:
        first_conv = self.learner.network.features[0]
        initial_weights = first_conv.weight.clone().detach()

        with tempfile.TemporaryDirectory() as temp_dir:
            ckpt_path = Path(temp_dir) / "test_model.pt"
            self.learner.save_checkpoint(ckpt_path, metadata={"curriculum_level": 1, "test": True})
            self.assertTrue(ckpt_path.exists())

            # Perturb weights
            with torch.no_grad():
                first_conv.weight.add_(1.0)
            self.assertFalse(torch.allclose(first_conv.weight, initial_weights))

            # Reload
            metadata = self.learner.load_checkpoint(ckpt_path)
            self.assertTrue(torch.allclose(first_conv.weight, initial_weights))
            self.assertEqual(metadata.get("curriculum_level"), 1)

    def test_goal_conditioned_policy_uses_goal_and_records_it_for_updates(self) -> None:
        learner = Learner(goal_conditioned=True, device="cpu")
        obs = self.world.reset(seed=7)
        action = learner.act(obs, record=True)

        self.assertIn(action, _ACTIONS)
        self.assertEqual(
            learner.current_trajectory.steps[0].goal_tensor.tolist(),
            [[1.0, 0.0, 0.0]],
        )
        self.assertIn("total_loss", learner.update())

    def test_goal_conditioned_policy_rejects_missing_goal(self) -> None:
        from dataclasses import replace

        learner = Learner(goal_conditioned=True, device="cpu")
        observation = self.world.reset(seed=7)
        with self.assertRaisesRegex(ValueError, "requires a structured goal"):
            learner.act(replace(observation, goal=None))

    def test_goal_conditioned_network_changes_logits_for_different_goals(self) -> None:
        observation = self.world.reset(seed=7)
        learner = Learner(goal_conditioned=True, device="cpu")
        image = learner.network.obs_to_tensor(
            observation.rgb, observation.width, observation.height
        )
        goal_a = torch.tensor([[0.0, 1.0, 0.0]])
        goal_b = torch.tensor([[0.0, 0.0, 1.0]])

        logits_a, _ = learner.network(image, goal_a)
        logits_b, _ = learner.network(image, goal_b)

        self.assertFalse(torch.equal(logits_a, logits_b))

    def test_pixels_only_policy_ignores_goal_field(self) -> None:
        from dataclasses import replace

        observation = self.world.reset(seed=7)
        changed_goal = replace(observation, goal=GoalSpec(GoalID.SYMBOL_B))
        pixels_only = Learner(goal_conditioned=False, device="cpu")

        self.assertEqual(
            pixels_only.act(observation, deterministic=True),
            pixels_only.act(changed_goal, deterministic=True),
        )

    def test_goal_conditioning_mode_is_checkpoint_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "goal-conditioned.pt"
            conditioned = Learner(goal_conditioned=True, device="cpu")
            conditioned.save_checkpoint(checkpoint)

            incompatible = Learner(goal_conditioned=False, device="cpu")
            with self.assertRaisesRegex(ValueError, "does not match"):
                incompatible.load_checkpoint(checkpoint)

            restored = Learner(goal_conditioned=True, device="cpu")
            restored.load_checkpoint(checkpoint)
            self.assertTrue(restored.goal_conditioned)


if __name__ == "__main__":
    unittest.main()
