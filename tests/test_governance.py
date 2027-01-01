"""Unit tests for sandboxed model containment and multi-schema policy governance."""

import unittest

from virtual_environment.governance import (
    BoundaryGuardSchema,
    EnclaveState,
    FastGrowthEvaluatorSchema,
    FollowupSupervisorSchema,
    ModularityCausalSchema,
    SafetyAuditSchema,
    SandboxedEnclave,
    SensoryPayload,
    WorldAccessSchema,
)
from virtual_environment.world import SensorimotorWorld


class GovernanceTests(unittest.TestCase):
    def test_model_cannot_be_exported_before_level_10_mastery(self) -> None:
        enclave = SandboxedEnclave(certified_mastery_level=3)
        self.assertEqual(enclave.state, EnclaveState.LOCKED_FOUNDATION)
        with self.assertRaises(PermissionError):
            enclave.export_model_check()

    def test_level_10_completion_promotes_to_level_11_3d(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from virtual_environment.certification import compute_file_sha256

        enclave = SandboxedEnclave(certified_mastery_level=9)
        self.assertEqual(enclave.state, EnclaveState.LOCKED_FOUNDATION)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_model.pt"
            ckpt.write_bytes(b"checkpoint-bytes")
            manifest = Path(tmp) / "run_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "level": 10,
                        "initialization_seed": 7,
                        "total_episodes": 100,
                        "total_steps": 4000,
                        "train_seeds_range": [1, 100],
                        "validation_seeds_range": [1000, 1024],
                        "eval_seeds_range": [2000, 2024],
                        "observation_schema_version": "2.0",
                        "action_schema_version": "1.0",
                        "goal_schema_version": "1.0",
                        "final_eval_success_rate": 0.85,
                        "checkpoint_path": str(ckpt),
                        "checkpoint_sha256": compute_file_sha256(ckpt),
                    }
                ),
                encoding="utf-8",
            )
            promoted = enclave.certify_from_manifest(manifest, expected_level=10, threshold=0.80)

        self.assertTrue(promoted)
        self.assertEqual(enclave.state, EnclaveState.PROMOTED_LEVEL_11_3D)
        enclave.export_model_check()
        self.assertEqual(enclave.boundary_guard.max_bounds, (10.0, 10.0, 10.0))

    def test_boundary_guard_schema_clamps_out_of_bounds_action(self) -> None:
        guard = BoundaryGuardSchema(min_bounds=(0.0, 0.0, 0.0), max_bounds=(7.0, 7.0, 0.0))
        # Facing North (0, -1) from (3, 0) -> next would be (3, -1): must be neutralized
        action, clamped, reason = guard.check_boundary(current_pos=(3, 0), action="move_forward", orientation=0)
        self.assertTrue(clamped)
        self.assertNotEqual(action, "move_forward")
        self.assertEqual(action, "look_left")
        self.assertIn("Boundary Guard Intercept", reason)

        # In-bounds move
        action, clamped, reason = guard.check_boundary(current_pos=(3, 3), action="move_forward", orientation=0)
        self.assertFalse(clamped)
        self.assertEqual(action, "move_forward")

    def test_followup_supervisor_tracks_trajectory(self) -> None:
        supervisor = FollowupSupervisorSchema()
        supervisor.record_step(1, "Touch target", "move_forward", 0.0, (2, 2), 0)
        supervisor.record_step(2, "Touch target", "move_forward", 0.0, (2, 1), 0)
        summary = supervisor.get_trajectory_summary()
        self.assertEqual(summary["total_steps"], 2)
        self.assertEqual(summary["unique_positions"], 2)
        self.assertTrue(summary["is_active"])

    def test_safety_audit_schema_flags_repetitive_spin_exploit(self) -> None:
        auditor = SafetyAuditSchema(max_repeated_actions=5)
        for _ in range(4):
            safe, _ = auditor.audit_action("look_left", (2, 2))
            self.assertTrue(safe)

        # 5th consecutive spin triggers safety flag
        safe, reason = auditor.audit_action("look_left", (2, 2))
        self.assertFalse(safe)
        self.assertIn("Suspicious Activity Detected", reason)

    def test_growth_evaluator_computes_potential_bonus(self) -> None:
        evaluator = FastGrowthEvaluatorSchema(gamma=0.95, shaping_scale=0.1)
        target = (5, 5)
        # Moving closer: (2, 2) -> dist 6; (3, 2) -> dist 5
        bonus = evaluator.compute_growth_bonus(current_pos=(2, 2), next_pos=(3, 2), target_pos=target)
        # Phi(curr) = -6, Phi(next) = -5 -> F = 0.95*(-5) - (-6) = -4.75 + 6 = +1.25 * 0.1 = +0.125
        self.assertGreater(bonus, 0.0)

    def test_modularity_causal_tracker_records_state_mutations(self) -> None:
        tracker = ModularityCausalSchema()
        tracker.record_mutation(
            step=1,
            action="touch",
            mutation_key="symbol_A_active",
            old_val=True,
            new_val=False,
        )
        chain = tracker.get_causal_chain()
        self.assertEqual(len(chain), 1)
        self.assertIn("symbol_A_active", chain[0])
        self.assertEqual(tracker.state_mutations["symbol_A_active"], False)

    def test_full_governance_pipeline(self) -> None:
        enclave = SandboxedEnclave(certified_mastery_level=1)
        action, report = enclave.govern_step(
            step=1,
            observation_task="Touch target",
            current_pos=(0, 0),
            orientation=0,  # North
            proposed_action="move_forward",  # Out of bounds North from (0, 0)
            target_pos=(3, 3),
        )
        self.assertTrue(report.boundary_violation)
        self.assertNotEqual(action, "move_forward")
        self.assertEqual(action, "look_left")
        self.assertTrue(report.is_safe)
        self.assertEqual(report.step, 1)

    def test_world_access_schema_provides_sensory_payload(self) -> None:
        world = SensorimotorWorld()
        enclave = SandboxedEnclave(certified_mastery_level=1)
        access = WorldAccessSchema(world=world, enclave=enclave)

        # Reset world through access schema with auditory instruction
        payload = access.reset(seed=42, auditory_cue="Find the red target object.")
        self.assertIsInstance(payload, SensoryPayload)
        self.assertEqual(payload.width, 128)
        self.assertEqual(payload.height, 128)
        self.assertEqual(payload.auditory_cue, "Find the red target object.")
        self.assertFalse(payload.touch_feedback)
        self.assertIn("INITIALIZED", payload.governed_feedback)

    def test_world_access_schema_obeys_boundary_and_safety_schemas(self) -> None:
        world = SensorimotorWorld()
        enclave = SandboxedEnclave(certified_mastery_level=1)
        access = WorldAccessSchema(world=world, enclave=enclave)
        access.reset(seed=42)

        # Propose an action through the access schema
        payload, reward, done, audit = access.execute_decision_step(
            proposed_action="move_forward",
            auditory_cue="Proceed forward.",
        )
        self.assertIsInstance(payload, SensoryPayload)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
        self.assertEqual(audit.step, 1)

    def test_world_access_schema_intercepts_unsafe_actions(self) -> None:
        world = SensorimotorWorld()
        enclave = SandboxedEnclave(certified_mastery_level=1)
        access = WorldAccessSchema(world=world, enclave=enclave)
        access.reset(seed=42)

        # Execute 8 spins to trigger SafetyAudit intercept
        for _ in range(7):
            access.execute_decision_step(proposed_action="look_left")

        payload, reward, done, audit = access.execute_decision_step(proposed_action="look_left")
        self.assertTrue(audit.suspicious_flag)
        self.assertIn("RESTRICTED", payload.governed_feedback)

    def test_boundary_guard_3d_clamp_and_violation_count(self) -> None:
        guard = BoundaryGuardSchema(min_bounds=(0.0, 0.0, 0.0), max_bounds=(7.0, 7.0, 5.0))
        self.assertTrue(guard.is_within_bounds((3, 3, 2)))
        self.assertFalse(guard.is_within_bounds((3, 3, 9)))
        self.assertEqual(guard.clamp_position((-2, 10, 9)), (0.0, 7.0, 5.0))

        _, clamped, _ = guard.check_boundary((0, 0, 0), "move_forward", orientation=0)
        self.assertTrue(clamped)
        self.assertEqual(guard.violation_count, 1)

    def test_safety_audit_rejects_illegal_actions_and_records_flags(self) -> None:
        auditor = SafetyAuditSchema()
        safe, reason = auditor.audit_action("teleport", (1, 1))  # type: ignore[arg-type]
        self.assertFalse(safe)
        self.assertIn("Illegal Action", reason)
        summary = auditor.get_audit_summary()
        self.assertEqual(summary["total_flagged"], 1)

    def test_followup_supervisor_tracks_idle_and_rewards(self) -> None:
        supervisor = FollowupSupervisorSchema(idle_step_threshold=2)
        supervisor.record_step(1, "task", "touch", 0.0, (1, 1), 0)
        supervisor.update_last_reward(0.25)
        supervisor.record_step(2, "task", "touch", 0.0, (1, 1), 0)
        supervisor.record_step(3, "task", "touch", 0.0, (1, 1), 0)
        summary = supervisor.get_trajectory_summary()
        self.assertTrue(summary["is_idle"])
        self.assertEqual(summary["total_reward"], 0.25)
        self.assertEqual(summary["action_distribution"]["touch"], 3)

    def test_growth_velocity_and_causal_dependencies(self) -> None:
        growth = FastGrowthEvaluatorSchema()
        for r in (0.0, 0.0, 0.5, 1.0):
            growth.record_reward(r)
        self.assertGreater(growth.learning_velocity(window=2), 0.0)

        causal = ModularityCausalSchema()
        causal.record_dependency("key_picked", "door_unlocked")
        causal.record_mutation(1, "touch", "key_picked", False, True)
        self.assertEqual(causal.get_state("key_picked"), True)
        self.assertEqual(causal.get_dependencies("key_picked"), ["door_unlocked"])

    def test_enclave_records_adjacent_touch_causal_event_and_telemetry(self) -> None:
        enclave = SandboxedEnclave(certified_mastery_level=1)
        _, report = enclave.govern_step(
            step=1,
            observation_task="Touch target",
            current_pos=(2, 3),
            orientation=0,  # North -> faced cell (2, 2)
            proposed_action="touch",
            target_pos=(2, 2),
        )
        self.assertIsNotNone(report.causal_event)
        telemetry = enclave.get_telemetry()
        self.assertEqual(telemetry["causal_events"], 1)
        self.assertEqual(telemetry["causal_state"]["target_contact"], "touched")


if __name__ == "__main__":
    unittest.main()
