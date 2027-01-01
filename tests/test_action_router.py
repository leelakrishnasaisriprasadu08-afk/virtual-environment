import json
from pathlib import Path
import tempfile
import unittest

from virtual_environment.action_router import (
    GovernedActionRouter,
    UnguidedActionRouter,
)
from virtual_environment.governance import EnclaveState, SandboxedEnclave
from virtual_environment.trainer import WorldTrainer
from virtual_environment.world import SensorimotorWorld


class ActionRouterIntegrationTests(unittest.TestCase):
    def test_unguided_router_preserves_baseline_with_zero_overrides(self) -> None:
        router = UnguidedActionRouter(SensorimotorWorld())
        router.reset(seed=12)
        _, rec = router.step("move_right", episode=1, seed=12)

        self.assertEqual(rec.mode, "unguided")
        self.assertEqual(rec.proposed_action, "move_right")
        self.assertEqual(rec.governed_action, "move_right")
        self.assertEqual(rec.growth_bonus, 0.0)
        self.assertEqual(rec.total_reward, rec.base_reward)
        self.assertFalse(rec.boundary_violation)
        evidence = router.get_evidence()
        self.assertFalse(evidence["makes_developmental_decisions"])
        self.assertEqual(evidence["overrides"], 0)

    def test_governed_router_records_interceptions_and_never_auto_promotes(self) -> None:
        enclave = SandboxedEnclave(certified_mastery_level=1)
        router = GovernedActionRouter(SensorimotorWorld(), enclave=enclave)
        router.reset(seed=42)

        # Trigger safety audit spin interception (8 consecutive look_left)
        last_rec = None
        for _ in range(8):
            _, last_rec = router.step("look_left", episode=1, seed=42)
        assert last_rec is not None
        self.assertEqual(last_rec.mode, "governed")
        self.assertTrue(last_rec.suspicious_flag)
        self.assertFalse(last_rec.is_safe)

        evidence = router.get_evidence()
        self.assertFalse(evidence["makes_developmental_decisions"])
        self.assertGreaterEqual(evidence["safety_flags"], 1)
        # Monitoring must never promote or alter enclave state
        self.assertEqual(enclave.state, EnclaveState.LOCKED_FOUNDATION)
        self.assertEqual(enclave.certified_level, 1)

    def test_trainer_supports_unguided_and_governed_with_trace_jsonl(self) -> None:
        for governed, expected_mode in ((False, "unguided"), (True, "governed")):
            with tempfile.TemporaryDirectory() as tmp:
                trainer = WorldTrainer(
                    level=1,
                    checkpoint_dir=tmp,
                    governed=governed,
                    initialization_seed=7,
                    record_trace=True,
                )
                manifest = trainer.train(
                    episodes=2,
                    eval_interval=2,
                    eval_episodes=2,
                    train_seed_start=10,
                    eval_seed_start=100,
                    test_seed_start=200,
                    verbose=False,
                    record_curriculum=False,
                )
                self.assertEqual(manifest.action_mode, expected_mode)
                self.assertEqual(manifest.eval_mode, expected_mode)
                self.assertEqual(manifest.level, 1)
                self.assertIsInstance(manifest.model_config, dict)
                self.assertIn("network_class", manifest.model_config)
                self.assertIn("num_parameters", manifest.model_config)
                self.assertEqual(len(manifest.checkpoint_sha256), 64)
                self.assertIsNotNone(manifest.trace_sha256)
                self.assertEqual(len(manifest.trace_sha256), 64)  # type: ignore[arg-type]
                self.assertIsNotNone(manifest.monitoring_evidence)
                self.assertIsNotNone(manifest.eval_evidence)
                assert manifest.monitoring_evidence is not None
                assert manifest.eval_evidence is not None
                self.assertFalse(manifest.monitoring_evidence["makes_developmental_decisions"])
                self.assertFalse(manifest.eval_evidence["makes_developmental_decisions"])
                self.assertEqual(manifest.eval_evidence["mode"], expected_mode)
                # Eval must use an isolated router and never pollute training step count
                self.assertEqual(manifest.monitoring_evidence["total_steps"], manifest.total_steps)
                self.assertIsNotNone(manifest.trace_path)

                trace_path = Path(manifest.trace_path)  # type: ignore[arg-type]
                self.assertTrue(trace_path.is_file())
                lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
                rows = [json.loads(line) for line in lines]
                train_rows = [r for r in rows if r["phase"] == "train"]
                test_rows = [r for r in rows if r["phase"] == "test"]
                self.assertEqual(len(train_rows), manifest.total_steps)
                self.assertGreater(len(test_rows), 0)
                sample = train_rows[0]
                for field_name in (
                    "episode",
                    "step",
                    "seed",
                    "mode",
                    "proposed_action",
                    "governed_action",
                    "base_reward",
                    "growth_bonus",
                    "total_reward",
                    "done",
                    "success",
                    "is_safe",
                    "boundary_violation",
                    "suspicious_flag",
                    "causal_event",
                    "schema_notes",
                ):
                    self.assertIn(field_name, sample)
                self.assertEqual(sample["mode"], expected_mode)


if __name__ == "__main__":
    unittest.main()
