from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from virtual_environment.monitoring_loop import (
    GovernanceReportEvaluator,
    IndependentReportVerifier,
    TelemetryObservation,
    TinyMonitorModel,
    run_monitoring_loop,
)
from virtual_environment.trainer import WorldTrainer


class MonitoringLoopTests(unittest.TestCase):
    def test_loop_runs_on_real_governed_training_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trainer = WorldTrainer(
                level=1,
                checkpoint_dir=tmp,
                governed=True,
                initialization_seed=7,
                record_trace=True,
            )
            manifest = trainer.train(
                episodes=3,
                eval_interval=3,
                eval_episodes=2,
                train_seed_start=10,
                eval_seed_start=100,
                test_seed_start=200,
                verbose=False,
                record_curriculum=False,
            )
            manifest_path = Path(tmp) / "run_manifest.json"
            report, verification, decision = run_monitoring_loop(
                manifest_path=manifest_path,
                trace_path=manifest.trace_path,
            )

            self.assertTrue(verification.verified, verification.discrepancies)
            self.assertEqual(report.monitor_kind, "deterministic-rule-baseline")
            self.assertFalse(report.is_learned_model)
            self.assertFalse(report.makes_promotion_decisions)
            self.assertTrue(decision.requires_verified_manifest)
            self.assertFalse(decision.approved_for_manifest_check)
            self.assertEqual(report.cited_metrics["total_episodes"], 3)
            self.assertEqual(report.cited_metrics["action_mode"], "governed")

    def test_verifier_catches_tampered_or_exaggerated_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trainer = WorldTrainer(
                level=1,
                checkpoint_dir=tmp,
                governed=False,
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
            manifest_path = Path(tmp) / "run_manifest.json"
            report, _, _ = run_monitoring_loop(
                manifest_path=manifest_path,
                trace_path=manifest.trace_path,
            )

            # Tamper with claimed score to simulate a dishonest/broken reporter
            tampered_metrics = dict(report.cited_metrics)
            tampered_metrics["final_eval_success_rate"] = 0.99
            tampered = replace(
                report,
                status="ready_for_gate",
                cited_metrics=tampered_metrics,
            )

            verification = IndependentReportVerifier().verify(
                tampered, manifest_path=manifest_path, trace_path=manifest.trace_path
            )
            self.assertFalse(verification.verified)
            self.assertTrue(any("final_eval_success_rate" in d for d in verification.discrepancies))

            decision = GovernanceReportEvaluator().decide(tampered, verification)
            self.assertEqual(decision.direction, "hold_and_diagnose")
            self.assertFalse(decision.approved_for_manifest_check)

    def test_monitor_diagnoses_collapse_paralysis_and_safety_risk(self) -> None:
        monitor = TinyMonitorModel()

        collapse = monitor.analyze(
            TelemetryObservation(
                action_mode="governed",
                total_episodes=10,
                total_steps=640,
                final_train_success_rate=0.05,
                final_eval_success_rate=0.0,
                boundary_interceptions=0,
                safety_flags=0,
                overrides=0,
                dominant_action="touch",
                dominant_action_ratio=0.95,
                touch_ratio=0.95,
                mean_loss_delta=0.0,
            )
        )
        self.assertEqual(collapse.status, "action_collapse")

        paralysis = monitor.analyze(
            TelemetryObservation(
                action_mode="governed",
                total_episodes=10,
                total_steps=640,
                final_train_success_rate=0.0,
                final_eval_success_rate=0.0,
                boundary_interceptions=0,
                safety_flags=0,
                overrides=0,
                dominant_action="move_forward",
                dominant_action_ratio=0.40,
                touch_ratio=0.0,
                mean_loss_delta=0.0,
            )
        )
        self.assertEqual(paralysis.status, "penalty_paralysis")

        safety = monitor.analyze(
            TelemetryObservation(
                action_mode="governed",
                total_episodes=10,
                total_steps=100,
                final_train_success_rate=0.1,
                final_eval_success_rate=0.0,
                boundary_interceptions=0,
                safety_flags=25,
                overrides=25,
                dominant_action="look_left",
                dominant_action_ratio=0.50,
                touch_ratio=0.10,
                mean_loss_delta=0.0,
            )
        )
        self.assertEqual(safety.status, "safety_risk")


if __name__ == "__main__":
    unittest.main()
