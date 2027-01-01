"""Security and integrity tests for certification bypass attempts."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException
from pydantic import ValidationError

from virtual_environment.certification import (
    ManifestVerificationError,
    VerifiedEvaluation,
    compute_file_sha256,
    verify_evaluation_manifest,
)
from virtual_environment.governance import (
    BoundaryGuardSchema,
    EnclaveState,
    SandboxedEnclave,
    get_containment_capabilities,
)
from virtual_environment.server import CertifyRequest, ResetRequest, certify_level


def _write_valid_manifest(tmp: Path, **overrides) -> tuple[Path, Path]:
    ckpt = tmp / "best_model.pt"
    ckpt.write_bytes(b"real-checkpoint-bytes")
    payload = {
        "level": 10,
        "initialization_seed": 7,
        "total_episodes": 200,
        "total_steps": 8000,
        "train_seeds_range": [1, 200],
        "validation_seeds_range": [1000, 1024],
        "eval_seeds_range": [2000, 2024],
        "observation_schema_version": "2.0",
        "action_schema_version": "1.0",
        "goal_schema_version": "1.0",
        "final_eval_success_rate": 0.88,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": compute_file_sha256(ckpt),
    }
    payload.update(overrides)
    manifest = tmp / "run_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest, ckpt


class CertificationBypassTests(unittest.TestCase):
    def test_direct_score_certification_is_blocked(self) -> None:
        enclave = SandboxedEnclave(certified_mastery_level=1)
        with self.assertRaises(PermissionError):
            enclave.certify_level_completion(level=10, held_out_score=1.0)
        self.assertEqual(enclave.state, EnclaveState.LOCKED_FOUNDATION)

    def test_forged_verified_evaluation_token_is_blocked(self) -> None:
        forged = VerifiedEvaluation(
            manifest_path="fake.json",
            level=10,
            held_out_score=1.0,
            eval_episodes=50,
            total_episodes=500,
            total_steps=10000,
            initialization_seed=0,
            checkpoint_path="fake.pt",
            checkpoint_sha256="",
            observation_schema_version="2.0",
            action_schema_version="1.0",
            goal_schema_version="1.0",
            _verifier_token="forged",
        )
        enclave = SandboxedEnclave(certified_mastery_level=1)
        with self.assertRaises(PermissionError):
            enclave.certify_from_verified_evaluation(forged)
        self.assertEqual(enclave.state, EnclaveState.LOCKED_FOUNDATION)

    def test_seed_leakage_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = _write_valid_manifest(
                Path(tmp),
                train_seeds_range=[1, 100],
                eval_seeds_range=[90, 120],
            )
            with self.assertRaisesRegex(ManifestVerificationError, "Seed leakage"):
                verify_evaluation_manifest(manifest, expected_level=10)

    def test_missing_checkpoint_and_sha_mismatch_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, _ = _write_valid_manifest(root, checkpoint_path=str(root / "missing.pt"))
            with self.assertRaisesRegex(ManifestVerificationError, "checkpoint file not found"):
                verify_evaluation_manifest(manifest, expected_level=10)

            manifest2, _ = _write_valid_manifest(root, checkpoint_sha256="0" * 64)
            with self.assertRaisesRegex(ManifestVerificationError, "SHA-256 mismatch"):
                verify_evaluation_manifest(manifest2, expected_level=10)

    def test_insufficient_episodes_and_invalid_scores_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m_small, _ = _write_valid_manifest(root, eval_seeds_range=[2000, 2005])
            with self.assertRaisesRegex(ManifestVerificationError, "Insufficient"):
                verify_evaluation_manifest(m_small, expected_level=10, min_eval_episodes=20)

            m_bad_score, _ = _write_valid_manifest(root, final_eval_success_rate=1.5)
            with self.assertRaisesRegex(ManifestVerificationError, "within \\[0.0, 1.0\\]"):
                verify_evaluation_manifest(m_bad_score, expected_level=10)

    def test_wrong_level_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = _write_valid_manifest(Path(tmp), level=2)
            with self.assertRaisesRegex(ManifestVerificationError, "level mismatch"):
                verify_evaluation_manifest(manifest, expected_level=10)

    def test_below_threshold_manifest_does_not_promote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = _write_valid_manifest(Path(tmp), final_eval_success_rate=0.50)
            enclave = SandboxedEnclave(certified_mastery_level=1)
            passed = enclave.certify_from_manifest(manifest, expected_level=10, threshold=0.80)
            self.assertFalse(passed)
            self.assertEqual(enclave.state, EnclaveState.LOCKED_FOUNDATION)
            with self.assertRaises(PermissionError):
                enclave.export_model_check()

    def test_valid_manifest_certifies_and_unlocks_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = _write_valid_manifest(Path(tmp), final_eval_success_rate=0.88)
            enclave = SandboxedEnclave(certified_mastery_level=1)
            passed = enclave.certify_from_manifest(manifest, expected_level=10, threshold=0.80)
            self.assertTrue(passed)
            self.assertEqual(enclave.state, EnclaveState.PROMOTED_LEVEL_11_3D)
            self.assertEqual(len(enclave.verified_certifications), 1)
            enclave.export_model_check()

    def test_server_rejects_client_controlled_certification_fields(self) -> None:
        with self.assertRaises(ValidationError):
            ResetRequest(level=1, track="agentic", seed=42, certified_level=10)  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            CertifyRequest(level=10, held_out_score=0.99)  # type: ignore[call-arg]
        with self.assertRaises(HTTPException) as ctx:
            certify_level(CertifyRequest(artifact_id="nonexistent_artifact", expected_level=10))
        self.assertEqual(ctx.exception.status_code, 403)
        with self.assertRaises(ValidationError):
            CertifyRequest(manifest_path="arbitrary/path.json", expected_level=10)  # type: ignore[call-arg]

    def test_boundary_interception_neutralizes_out_of_bounds_move(self) -> None:
        guard = BoundaryGuardSchema(min_bounds=(0.0, 0.0, 0.0), max_bounds=(7.0, 7.0, 0.0))
        governed, clamped, _ = guard.check_boundary((0, 0), "move_forward", orientation=0)
        self.assertTrue(clamped)
        self.assertEqual(governed, "look_left")
        self.assertEqual(guard.violation_count, 1)

    def test_containment_capabilities_declare_app_level_only(self) -> None:
        caps = get_containment_capabilities()
        self.assertEqual(caps["enforcement_layer"], "application-level-python-wrapper")
        self.assertFalse(caps["os_sandbox_active"])
        self.assertFalse(caps["network_isolation"])
        self.assertFalse(caps["filesystem_isolation"])
        self.assertFalse(caps["process_isolation"])

    def test_tampered_trace_file_fails_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "interaction_trace.jsonl"
            trace.write_text('{"step": 1}\n', encoding="utf-8")
            manifest, _ = _write_valid_manifest(
                root,
                trace_path=str(trace),
                trace_sha256=compute_file_sha256(trace),
            )
            # Valid before tampering
            verified = verify_evaluation_manifest(manifest, expected_level=10)
            self.assertTrue(verified.is_authentic())

            # Tamper with trace -> rejected
            trace.write_text('{"step": 999, "forged": true}\n', encoding="utf-8")
            with self.assertRaisesRegex(ManifestVerificationError, "Trace SHA-256 mismatch"):
                verify_evaluation_manifest(manifest, expected_level=10)


if __name__ == "__main__":
    unittest.main()
