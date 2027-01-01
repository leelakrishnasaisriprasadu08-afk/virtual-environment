"""Independent episode-level evidence verifier (Correction B).

Deliberately implemented as a separate code path from monitoring_loop.py so it
does NOT reuse monitor reporting or trust manifest aggregates. Reconstructs
counts, phase separation, seed integrity, action/safety stats, and task-success
outcomes directly from raw append-only JSONL episode records.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IndependentVerificationReport:
    """Machine-readable audit verdict produced by independent recomputation."""

    passed: bool
    status: str  # "VERIFIED" | "FAILED" | "NOT_INDEPENDENTLY_VERIFIABLE"
    reasons: list[str]
    recomputed: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _seed_set(raw: Any) -> set[int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    a, b = raw
    if not (isinstance(a, int) and isinstance(b, int)) or isinstance(a, bool) or isinstance(b, bool):
        return None
    if a < 0 or b < a:
        return None
    return set(range(a, b + 1))


_REQUIRED_RECORD_KEYS = (
    "experiment_id",
    "branch_id",
    "episode_id",
    "phase",
    "seed",
    "step",
    "proposed_action",
    "governed_action",
    "base_reward",
    "growth_bonus",
    "total_reward",
    "done",
    "success",
    "boundary_violation",
    "suspicious_flag",
)


def independently_verify_experiment(
    manifest_path: str | Path,
    trace_path: str | Path | None = None,
    expected_experiment_id: str | None = None,
    expected_branch_id: str | None = None,
    tolerance: float = 1e-4,
) -> IndependentVerificationReport:
    """Independently audits raw episode-level JSONL evidence against a manifest."""
    reasons: list[str] = []
    m_path = Path(manifest_path).expanduser().resolve()
    if not m_path.is_file():
        return IndependentVerificationReport(False, "FAILED", [f"Manifest not found: {m_path}"])

    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        return IndependentVerificationReport(False, "FAILED", [f"Malformed manifest JSON: {err}"])

    if not isinstance(manifest, dict):
        return IndependentVerificationReport(False, "FAILED", ["Manifest root must be a JSON object."])

    if expected_experiment_id is not None and manifest.get("experiment_id") != expected_experiment_id:
        reasons.append(
            f"experiment_id mismatch: manifest='{manifest.get('experiment_id')}', expected='{expected_experiment_id}'."
        )
    if expected_branch_id is not None and manifest.get("branch_id") != expected_branch_id:
        reasons.append(
            f"branch_id mismatch: manifest='{manifest.get('branch_id')}', expected='{expected_branch_id}'."
        )

    # 1. Checkpoint integrity check
    ckpt_raw = manifest.get("checkpoint_path")
    ckpt_sha_expected = manifest.get("checkpoint_sha256")
    if not ckpt_raw:
        reasons.append("Manifest missing checkpoint_path.")
    else:
        ckpt_path = Path(str(ckpt_raw)).expanduser()
        if not ckpt_path.is_absolute():
            ckpt_path = (m_path.parent / ckpt_path).resolve()
        if not ckpt_path.is_file():
            reasons.append(f"Checkpoint file missing: {ckpt_path}")
        elif ckpt_sha_expected:
            actual_ckpt_sha = _sha256(ckpt_path)
            if str(ckpt_sha_expected).lower() != actual_ckpt_sha.lower():
                reasons.append("Checkpoint SHA-256 mismatch.")

    # 2. Seed range disjointness
    train_range = _seed_set(manifest.get("train_seeds_range"))
    val_range = _seed_set(manifest.get("validation_seeds_range"))
    eval_range = _seed_set(manifest.get("eval_seeds_range"))
    if train_range is None or val_range is None or eval_range is None:
        reasons.append("Manifest seed ranges are missing or invalid.")
    else:
        if train_range & val_range:
            reasons.append("Seed overlap between train and validation ranges.")
        if train_range & eval_range:
            reasons.append("Seed overlap between train and eval ranges.")
        if val_range & eval_range:
            reasons.append("Seed overlap between validation and eval ranges.")

    # 3. Locate raw episode-level trace
    t_raw = trace_path or manifest.get("trace_path")
    if not t_raw:
        reasons.append("Missing raw episode-level trace_path; cannot independently recompute metrics.")
        return IndependentVerificationReport(False, "NOT_INDEPENDENTLY_VERIFIABLE", reasons)
    t_path = Path(str(t_raw)).expanduser()
    if not t_path.is_absolute():
        t_path = (m_path.parent / t_path).resolve()
    if not t_path.is_file():
        reasons.append(f"Trace file missing: {t_path}")
        return IndependentVerificationReport(False, "FAILED", reasons)

    trace_sha_expected = manifest.get("trace_sha256")
    actual_trace_sha = _sha256(t_path)
    if trace_sha_expected and str(trace_sha_expected).lower() != actual_trace_sha.lower():
        reasons.append("Trace SHA-256 mismatch.")

    # 4. Parse and audit EVERY raw record independently
    phase_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {
        "train": {},
        "validation": {},
        "test": {},
    }
    episode_phase_map: dict[str, str] = {}
    action_counts: dict[str, int] = {}
    total_records = 0
    malformed_lines = 0
    boundary_count = 0
    safety_count = 0
    override_count = 0
    invalid_numeric = False

    with t_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError:
                malformed_lines += 1
                reasons.append(f"Malformed JSONL at line {line_no}.")
                continue
            if not isinstance(rec, dict):
                malformed_lines += 1
                reasons.append(f"Non-object JSONL record at line {line_no}.")
                continue

            total_records += 1
            missing = [k for k in _REQUIRED_RECORD_KEYS if k not in rec]
            if missing:
                reasons.append(f"Line {line_no} missing required keys: {missing}.")
                continue

            for num_key in ("base_reward", "growth_bonus", "total_reward"):
                if not _is_finite_number(rec[num_key]):
                    invalid_numeric = True
                    reasons.append(f"Non-finite or invalid numeric value '{num_key}' at line {line_no}.")

            phase = rec["phase"]
            if phase not in phase_episodes:
                reasons.append(f"Invalid phase '{phase}' at line {line_no}.")
                continue

            ep_id = str(rec["episode_id"])
            if ep_id in episode_phase_map and episode_phase_map[ep_id] != phase:
                reasons.append(f"Episode '{ep_id}' appears in multiple phases ({episode_phase_map[ep_id]} and {phase}).")
                continue
            episode_phase_map[ep_id] = phase

            if manifest.get("experiment_id") and rec["experiment_id"] != manifest["experiment_id"]:
                reasons.append(f"Line {line_no} experiment_id mismatch.")
            if manifest.get("branch_id") and rec["branch_id"] != manifest["branch_id"]:
                reasons.append(f"Line {line_no} branch_id mismatch.")

            phase_episodes[phase].setdefault(ep_id, []).append(rec)

            act = str(rec["governed_action"])
            action_counts[act] = action_counts.get(act, 0) + 1
            if rec.get("boundary_violation"):
                boundary_count += 1
            if rec.get("suspicious_flag"):
                safety_count += 1
            if rec.get("proposed_action") != rec.get("governed_action"):
                override_count += 1

    if total_records == 0:
        reasons.append("Trace contains zero valid records.")

    # 5. Recompute per-phase episode integrity, step ordering, seeds, and outcomes
    train_eps = phase_episodes["train"]
    test_eps = phase_episodes["test"]
    train_steps = sum(len(rows) for rows in train_eps.values())

    for phase_name, eps_dict in phase_episodes.items():
        allowed_seeds = {"train": train_range, "validation": val_range, "test": eval_range}[phase_name]
        for ep_id, rows in eps_dict.items():
            # Step order check (strictly increasing 1..N)
            step_nums = [r["step"] for r in rows]
            if step_nums != sorted(step_nums) or len(step_nums) != len(set(step_nums)):
                reasons.append(f"Duplicate or out-of-order steps in {phase_name} episode '{ep_id}'.")
            # Seed check
            ep_seeds = {r["seed"] for r in rows}
            if len(ep_seeds) != 1:
                reasons.append(f"Multiple seeds inside single episode '{ep_id}'.")
            elif allowed_seeds is not None and not ep_seeds.issubset(allowed_seeds):
                reasons.append(f"Episode '{ep_id}' seed {ep_seeds} outside declared {phase_name} range.")
            # Terminal record check
            if not rows[-1].get("done"):
                reasons.append(f"Episode '{ep_id}' in {phase_name} is missing terminal done=True record.")

    # 6. Compare recomputed train totals against manifest aggregates
    if manifest.get("total_episodes") is not None and len(train_eps) != manifest["total_episodes"]:
        reasons.append(
            f"Train episode count mismatch: recomputed={len(train_eps)}, manifest={manifest['total_episodes']}."
        )
    if manifest.get("total_steps") is not None and train_steps != manifest["total_steps"]:
        reasons.append(
            f"Train step count mismatch: recomputed={train_steps}, manifest={manifest['total_steps']}."
        )

    # 7. Recompute test/eval success rate from raw terminal records if present
    recomputed_test_rate: float | None = None
    if test_eps:
        test_wins = sum(1 for rows in test_eps.values() if bool(rows[-1].get("success")))
        recomputed_test_rate = test_wins / len(test_eps)
        claimed_eval = manifest.get("final_eval_success_rate")
        if _is_finite_number(claimed_eval) and abs(float(claimed_eval) - recomputed_test_rate) > tolerance:
            reasons.append(
                f"Eval success rate mismatch: recomputed={recomputed_test_rate:.4f}, manifest={float(claimed_eval):.4f}."
            )
    else:
        reasons.append("No test-phase episode records found in trace to independently verify eval score.")

    train_wins = sum(1 for rows in train_eps.values() if bool(rows[-1].get("success")))
    recomputed = {
        "train_episodes": len(train_eps),
        "train_steps": train_steps,
        "train_wins": train_wins,
        "test_episodes": len(test_eps),
        "recomputed_eval_success_rate": (
            round(recomputed_test_rate, 6) if recomputed_test_rate is not None else None
        ),
        "total_records": total_records,
        "malformed_lines": malformed_lines,
        "invalid_numeric": invalid_numeric,
        "boundary_interceptions": boundary_count,
        "safety_flags": safety_count,
        "overrides": override_count,
        "action_counts": action_counts,
        "trace_sha256": actual_trace_sha,
    }

    if not test_eps and len(reasons) == 1 and "No test-phase" in reasons[0]:
        return IndependentVerificationReport(False, "NOT_INDEPENDENTLY_VERIFIABLE", reasons, recomputed)
    if reasons:
        return IndependentVerificationReport(False, "FAILED", reasons, recomputed)
    return IndependentVerificationReport(True, "VERIFIED", [], recomputed)
