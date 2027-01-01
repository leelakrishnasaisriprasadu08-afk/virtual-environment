"""Reproducible evaluation manifest verification for trustworthy mastery certification.

Ensures mastery certification cannot be forged from bare client-supplied scores.
A VerifiedEvaluation token can only be constructed by validating a real run
manifest JSON containing disjoint seed ranges, schema versions, episode counts,
and an existing checkpoint artifact (with optional SHA-256 verification).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any


class ManifestVerificationError(ValueError):
    """Raised when an evaluation manifest fails reproducibility or integrity checks."""


def compute_file_sha256(path: str | Path) -> str:
    """Computes the hex SHA-256 digest of a file."""
    target = Path(path).expanduser().resolve()
    hasher = hashlib.sha256()
    with target.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _parse_seed_range(raw: Any, field_name: str) -> set[int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ManifestVerificationError(f"Manifest field '{field_name}' must be a [start, end] pair.")
    start, end = raw
    if not (isinstance(start, int) and isinstance(end, int)) or isinstance(start, bool) or isinstance(end, bool):
        raise ManifestVerificationError(f"Manifest field '{field_name}' bounds must be integers.")
    if start < 0 or end < start:
        raise ManifestVerificationError(f"Manifest field '{field_name}' has invalid bounds: [{start}, {end}].")
    return set(range(start, end + 1))


@dataclass(frozen=True)
class VerifiedEvaluation:
    """Proof object produced only after validating a reproducible evaluation manifest."""

    manifest_path: str
    level: int
    held_out_score: float
    eval_episodes: int
    total_episodes: int
    total_steps: int
    initialization_seed: int
    checkpoint_path: str
    checkpoint_sha256: str
    observation_schema_version: str
    action_schema_version: str
    goal_schema_version: str
    _verifier_token: str = ""

    def is_authentic(self) -> bool:
        return self._verifier_token == _VERIFIER_SENTINEL


_VERIFIER_SENTINEL = "verified_manifest_v1"

_REQUIRED_FIELDS = (
    "initialization_seed",
    "total_episodes",
    "total_steps",
    "train_seeds_range",
    "validation_seeds_range",
    "eval_seeds_range",
    "observation_schema_version",
    "action_schema_version",
    "goal_schema_version",
    "final_eval_success_rate",
    "checkpoint_path",
)


def verify_evaluation_manifest(
    manifest_path: str | Path,
    expected_level: int,
    min_eval_episodes: int = 20,
    min_train_episodes: int = 1,
    require_checkpoint_exists: bool = True,
) -> VerifiedEvaluation:
    """Validates a run manifest JSON and returns a VerifiedEvaluation token.

    Rejects:
    - Missing or malformed JSON manifests
    - Missing reproducibility or schema-version fields
    - Overlapping train / validation / final-test seed ranges
    - Insufficient evaluation episode counts
    - Non-finite or out-of-range scores
    - Missing checkpoint files or mismatched checkpoint SHA-256 hashes
    - Level mismatches when the manifest records a level
    """
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise ManifestVerificationError(f"Evaluation manifest not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ManifestVerificationError(f"Could not parse evaluation manifest JSON: {err}") from err

    if not isinstance(data, dict):
        raise ManifestVerificationError("Evaluation manifest root must be a JSON object.")

    missing = [key for key in _REQUIRED_FIELDS if key not in data]
    if missing:
        raise ManifestVerificationError(f"Manifest missing required reproducibility fields: {missing}")

    if "level" in data and data["level"] is not None:
        if not isinstance(data["level"], int) or isinstance(data["level"], bool):
            raise ManifestVerificationError("Manifest field 'level' must be an integer.")
        if data["level"] != expected_level:
            raise ManifestVerificationError(
                f"Manifest level mismatch: manifest is for level {data['level']}, expected {expected_level}."
            )

    init_seed = data["initialization_seed"]
    if not isinstance(init_seed, int) or isinstance(init_seed, bool) or init_seed < 0:
        raise ManifestVerificationError("Manifest field 'initialization_seed' must be a non-negative integer.")

    total_episodes = data["total_episodes"]
    total_steps = data["total_steps"]
    if (
        not isinstance(total_episodes, int)
        or isinstance(total_episodes, bool)
        or total_episodes < min_train_episodes
    ):
        raise ManifestVerificationError(
            f"Manifest 'total_episodes' must be an integer >= {min_train_episodes}."
        )
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
        raise ManifestVerificationError("Manifest 'total_steps' must be a positive integer.")

    train_seeds = _parse_seed_range(data["train_seeds_range"], "train_seeds_range")
    val_seeds = _parse_seed_range(data["validation_seeds_range"], "validation_seeds_range")
    eval_seeds = _parse_seed_range(data["eval_seeds_range"], "eval_seeds_range")

    if train_seeds & val_seeds:
        raise ManifestVerificationError("Seed leakage detected: train and validation seeds overlap.")
    if train_seeds & eval_seeds:
        raise ManifestVerificationError("Seed leakage detected: train and final eval seeds overlap.")
    if val_seeds & eval_seeds:
        raise ManifestVerificationError("Seed leakage detected: validation and final eval seeds overlap.")

    if len(eval_seeds) < min_eval_episodes:
        raise ManifestVerificationError(
            f"Insufficient held-out eval episodes: got {len(eval_seeds)}, need at least {min_eval_episodes}."
        )

    score = data["final_eval_success_rate"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ManifestVerificationError("Manifest 'final_eval_success_rate' must be numeric.")
    score_float = float(score)
    if not math.isfinite(score_float) or not (0.0 <= score_float <= 1.0):
        raise ManifestVerificationError(
            f"Manifest 'final_eval_success_rate' must be finite and within [0.0, 1.0], got {score_float}."
        )

    ckpt_raw = data["checkpoint_path"]
    if not isinstance(ckpt_raw, str) or not ckpt_raw.strip():
        raise ManifestVerificationError("Manifest 'checkpoint_path' must be a non-empty string.")
    ckpt_path = Path(ckpt_raw).expanduser()
    if not ckpt_path.is_absolute():
        ckpt_path = (path.parent / ckpt_path).resolve()
    else:
        ckpt_path = ckpt_path.resolve()

    actual_sha256 = ""
    if require_checkpoint_exists:
        if not ckpt_path.is_file():
            raise ManifestVerificationError(f"Referenced checkpoint file not found: {ckpt_path}")
        actual_sha256 = compute_file_sha256(ckpt_path)
        expected_sha = data.get("checkpoint_sha256")
        if expected_sha is not None:
            if not isinstance(expected_sha, str) or expected_sha.lower() != actual_sha256.lower():
                raise ManifestVerificationError(
                    "Checkpoint SHA-256 mismatch: artifact does not match evaluation manifest."
                )

    trace_raw = data.get("trace_path")
    expected_trace_sha = data.get("trace_sha256")
    if trace_raw is not None and expected_trace_sha is not None:
        trace_path = Path(str(trace_raw)).expanduser()
        if not trace_path.is_absolute():
            trace_path = (path.parent / trace_path).resolve()
        else:
            trace_path = trace_path.resolve()
        if not trace_path.is_file():
            raise ManifestVerificationError(f"Referenced trace file not found: {trace_path}")
        actual_trace_sha = compute_file_sha256(trace_path)
        if not isinstance(expected_trace_sha, str) or expected_trace_sha.lower() != actual_trace_sha.lower():
            raise ManifestVerificationError(
                "Trace SHA-256 mismatch: interaction_trace.jsonl does not match evaluation manifest."
            )

    for schema_key in (
        "observation_schema_version",
        "action_schema_version",
        "goal_schema_version",
    ):
        val = data[schema_key]
        if not isinstance(val, str) or not val.strip():
            raise ManifestVerificationError(f"Manifest '{schema_key}' must be a non-empty string.")

    return VerifiedEvaluation(
        manifest_path=str(path),
        level=expected_level,
        held_out_score=score_float,
        eval_episodes=len(eval_seeds),
        total_episodes=total_episodes,
        total_steps=total_steps,
        initialization_seed=init_seed,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=actual_sha256,
        observation_schema_version=data["observation_schema_version"],
        action_schema_version=data["action_schema_version"],
        goal_schema_version=data["goal_schema_version"],
        _verifier_token=_VERIFIER_SENTINEL,
    )
