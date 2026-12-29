import unittest

from virtual_environment.baselines import (
    RandomPolicy,
    ScriptedSymbolPolicy,
    ScriptedVisualPolicy,
    benchmark_policy,
)
from virtual_environment.symbols_world import SymbolWorld
from virtual_environment.world import SensorimotorWorld, _ACTIONS


class BaselinesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world = SensorimotorWorld()

    def test_random_policy_produces_valid_actions_deterministically(self) -> None:
        policy1 = RandomPolicy(seed=42)
        policy2 = RandomPolicy(seed=42)
        obs = self.world.reset(seed=1)

        actions1 = [policy1.act(obs) for _ in range(10)]
        actions2 = [policy2.act(obs) for _ in range(10)]

        self.assertEqual(actions1, actions2)
        for action in actions1:
            self.assertIn(action, _ACTIONS)

    def test_scripted_policy_achieves_perfect_success_on_evaluation_seeds(self) -> None:
        policy = ScriptedVisualPolicy()
        report = benchmark_policy(policy, self.world, seeds=range(1, 11))

        self.assertEqual(report.total_episodes, 10)
        self.assertEqual(report.success_rate, 1.0)
        self.assertGreater(report.mean_reward, 0.99)
        self.assertLess(report.mean_steps, 20.0)
        for ep in report.episodes:
            self.assertTrue(ep.success)
            self.assertEqual(ep.reward, 1.0)

    def test_random_policy_has_low_accidental_success_rate(self) -> None:
        policy = RandomPolicy(seed=123)
        report = benchmark_policy(policy, self.world, seeds=range(1, 11))

        self.assertEqual(report.total_episodes, 10)
        # Random wandering in a 64-step limit rarely finds and touches the target
        self.assertLessEqual(report.success_rate, 0.40)

    def test_scripted_symbol_policy_achieves_perfect_success_on_level_2(self) -> None:
        symbol_world = SymbolWorld()
        policy = ScriptedSymbolPolicy()
        report = benchmark_policy(policy, symbol_world, seeds=range(1, 11))

        self.assertEqual(report.total_episodes, 10)
        self.assertEqual(report.success_rate, 1.0)
        self.assertGreater(report.mean_reward, 0.99)
        self.assertLess(report.mean_steps, 20.0)
        for ep in report.episodes:
            self.assertTrue(ep.success)
            self.assertEqual(ep.reward, 1.0)

    def test_random_symbol_policy_has_low_success_on_level_2(self) -> None:
        symbol_world = SymbolWorld()
        policy = RandomPolicy(seed=42)
        report = benchmark_policy(policy, symbol_world, seeds=range(1, 11))

        self.assertEqual(report.total_episodes, 10)
        self.assertLessEqual(report.success_rate, 0.40)


if __name__ == "__main__":
    unittest.main()
