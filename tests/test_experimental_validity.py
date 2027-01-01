"""Adversarial & validity tests for Corrections A-E."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from virtual_environment.action_router import factorial_arm_name, make_factorial_router
from virtual_environment.artifact_registry import ArtifactRegistry, RegistrySecurityError
from virtual_environment.development_experiments import BranchEvaluator, LineageTree
from virtual_environment.independent_verifier import independently_verify_experiment
from virtual_environment.learner import Learner
from virtual_environment.learner.models import PixelPolicyNetwork
from virtual_environment.trainer import WorldTrainer
from virtual_environment.world import SensorimotorWorld


def _run_mini_exp(tmp: Path, enable_governance: bool, enable_shaping: bool, branch_id: str = "branch_0"):
    torch.manual_seed(7)
    learner = Learner(learning_rate=3e-4)
    trainer = WorldTrainer(
        level=1,
        learner=learner,
        world=SensorimotorWorld(),
        checkpoint_dir=tmp,
        enable_governance=enable_governance,
        enable_shaping=enable_shaping,
        experiment_id="exp_test_01",
        branch_id=branch_id,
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
    return manifest, tmp / "run_manifest.json", Path(manifest.trace_path)  # type: ignore[arg-type]


class ExperimentalValidityTests(unittest.TestCase):
    def test_2x2_factorial_arms_are_independent(self) -> None:
        expected = [
            (False, False, "baseline", 0.0),
            (True, False, "governance_only", 0.0),
            (False, True, "shaping_only", None),
            (True, True, "combined", None),
        ]
        for gov, shp, name, fixed_bonus in expected:
            self.assertEqual(factorial_arm_name(gov, shp), name)
            r = make_factorial_router(SensorimotorWorld(), enable_governance=gov, enable_shaping=shp)
            r.reset(seed=12)
            _, rec = r.step("move_right", episode=1, seed=12, phase="train")
            self.assertEqual(rec.enable_governance, gov)
            self.assertEqual(rec.enable_shaping, shp)
            if fixed_bonus is not None:
                self.assertEqual(rec.growth_bonus, fixed_bonus)

    def test_independent_verifier_accepts_valid_run_and_rejects_adversarial_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, m_path, t_path = _run_mini_exp(root, enable_governance=True, enable_shaping=False)

            ok_report = independently_verify_experiment(m_path, trace_path=t_path)
            self.assertTrue(ok_report.passed, ok_report.reasons)
            self.assertEqual(ok_report.status, "VERIFIED")

            # 1. Missing trace -> NOT_INDEPENDENTLY_VERIFIABLE
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            no_trace = root / "no_trace.json"
            m_no_trace = dict(m_data)
            m_no_trace.pop("trace_path", None)
            no_trace.write_text(json.dumps(m_no_trace), encoding="utf-8")
            self.assertEqual(independently_verify_experiment(no_trace).status, "NOT_INDEPENDENTLY_VERIFIABLE")

            # 2. Tampered trace -> FAILED (SHA mismatch)
            orig_trace = t_path.read_text(encoding="utf-8")
            t_path.write_text(orig_trace + '{"corrupted": true}\n', encoding="utf-8")
            self.assertEqual(independently_verify_experiment(m_path, trace_path=t_path).status, "FAILED")
            t_path.write_text(orig_trace, encoding="utf-8")

            # 3. Malformed JSONL -> FAILED
            bad_t = root / "bad.jsonl"
            bad_t.write_text("{not-json\n", encoding="utf-8")
            self.assertFalse(independently_verify_experiment(m_path, trace_path=bad_t).passed)

            # 4. Aggregate mismatch -> FAILED
            m_bad_agg = dict(m_data)
            m_bad_agg["total_episodes"] = 999
            bad_agg = root / "bad_agg.json"
            bad_agg.write_text(json.dumps(m_bad_agg), encoding="utf-8")
            res = independently_verify_experiment(bad_agg, trace_path=t_path)
            self.assertFalse(res.passed)
            self.assertTrue(any("Train episode count mismatch" in r for r in res.reasons))

            # 5. Tampered checkpoint -> FAILED
            ckpt = Path(m_data["checkpoint_path"])
            orig_bytes = ckpt.read_bytes()
            ckpt.write_bytes(orig_bytes + b"tamper")
            self.assertFalse(independently_verify_experiment(m_path, trace_path=t_path).passed)
            ckpt.write_bytes(orig_bytes)

            # 6. Duplicate episode across phases + non-finite number -> FAILED
            lines = [json.loads(l) for l in orig_trace.strip().splitlines()]
            lines[0]["phase"] = "test"
            lines[0]["episode_id"] = lines[-1]["episode_id"]
            lines[0]["base_reward"] = float("nan")
            dup_t = root / "dup.jsonl"
            dup_t.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
            res_dup = independently_verify_experiment(m_path, trace_path=dup_t)
            self.assertFalse(res_dup.passed)
            self.assertTrue(any("Non-finite" in r for r in res_dup.reasons))

    def test_artifact_registry_blocks_traversal_and_bad_signatures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, m_path, _ = _run_mini_exp(root / "run", enable_governance=False, enable_shaping=False)
            reg = ArtifactRegistry(root / "registry", signing_secret="test-secret-value-123456")

            reg.register_manifest("valid_run_1", m_path)
            resolved = reg.resolve_and_verify("valid_run_1")
            self.assertTrue(resolved.is_file())

            with self.assertRaises(RegistrySecurityError):
                reg.resolve_and_verify("../escape")
            with self.assertRaises(RegistrySecurityError):
                reg.resolve_and_verify("unknown_id")

            # Tamper signature -> rejected
            data = json.loads(resolved.read_text(encoding="utf-8"))
            data["server_signature"] = "0" * 64
            resolved.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(RegistrySecurityError):
                reg.resolve_and_verify("valid_run_1")

    def test_strict_lineage_rejects_wrong_parent_and_wrong_branch_artifact(self) -> None:
        torch.manual_seed(7)
        parent_model = PixelPolicyNetwork()
        unrelated_model = PixelPolicyNetwork()
        with torch.no_grad():
            next(unrelated_model.parameters()).add_(1.0)

        tree = LineageTree()
        root_node = tree.create_root(parent_model, level=1)

        with self.assertRaisesRegex(ValueError, "Lineage violation"):
            tree.clone_branch(root_node.branch_id, "autonomous_decision", "Bad clone", model=unrelated_model)

        child = tree.clone_branch(root_node.branch_id, "autonomous_decision", "Valid clone", model=parent_model)
        self.assertEqual(child.parent_checkpoint_sha256, child.child_init_checkpoint_sha256)

        with tempfile.TemporaryDirectory() as tmp:
            _, m_path, t_path = _run_mini_exp(
                Path(tmp), enable_governance=True, enable_shaping=False, branch_id="wrong_branch"
            )
            evaluator = BranchEvaluator()
            evaluated = evaluator.evaluate_branch_from_artifacts(
                child, manifest_path=m_path, trace_path=t_path, enforce_branch_id=True
            )
            self.assertEqual(evaluated.status, "pruned")
            self.assertFalse(evaluated.verified_source)
            self.assertIn("branch_id mismatch", evaluated.prune_reason or "")


if __name__ == "__main__":
    unittest.main()
