"""Observer -> Reporter -> Governance -> Independent Verifier loop.

Implements a lightweight, deterministic monitoring pipeline that:
1. Observes structured RunManifest + interaction_trace.jsonl telemetry.
2. Produces an evidence-based DevelopmentReport (never alters enclave state).
3. Independently verifies every claimed metric against raw artifacts on disk.
4. Feeds ONLY verified reports into GovernanceReportEvaluator to recommend
   the next development direction (still requiring manifest certification for
   any level promotion or export).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TelemetryObservation:
    """Structured observation input consumed by TinyMonitorModel."""

    action_mode: str
    total_episodes: int
    total_steps: int
    final_train_success_rate: float
    final_eval_success_rate: float
    boundary_interceptions: int
    safety_flags: int
    overrides: int
    dominant_action: str
    dominant_action_ratio: float
    touch_ratio: float
    mean_loss_delta: float


@dataclass(frozen=True)
class DevelopmentReport:
    """Evidence-based report emitted by a monitor (explicitly declaring its kind)."""

    status: str
    confidence: float
    cited_metrics: dict[str, Any]
    evidence: list[str]
    recommended_action: str
    monitor_kind: str = "deterministic-rule-baseline"
    is_learned_model: bool = False
    makes_promotion_decisions: bool = False


@dataclass(frozen=True)
class VerificationResult:
    """Output of independent cross-checking against raw manifest & trace files."""

    verified: bool
    discrepancies: list[str]
    recomputed_metrics: dict[str, Any]


@dataclass(frozen=True)
class GovernanceDecision:
    """Next development direction issued by GovernanceReportEvaluator."""

    direction: str
    approved_for_manifest_check: bool
    requires_verified_manifest: bool
    reasons: list[str]


def _compute_trace_stats(trace_path: str | Path | None) -> dict[str, Any]:
    """Independently scans interaction_trace.jsonl for action and schema counts."""
    counts: dict[str, int] = {}
    total_steps = 0
    boundary_interceptions = 0
    safety_flags = 0
    overrides = 0
    if trace_path is None:
        return {
            "total_steps": 0,
            "boundary_interceptions": 0,
            "safety_flags": 0,
            "overrides": 0,
            "dominant_action": "none",
            "dominant_action_ratio": 0.0,
            "touch_ratio": 0.0,
        }
    path = Path(trace_path).expanduser()
    if not path.is_file():
        return {
            "total_steps": 0,
            "boundary_interceptions": 0,
            "safety_flags": 0,
            "overrides": 0,
            "dominant_action": "none",
            "dominant_action_ratio": 0.0,
            "touch_ratio": 0.0,
        }
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            total_steps += 1
            act = str(row.get("governed_action", "unknown"))
            counts[act] = counts.get(act, 0) + 1
            if row.get("boundary_violation"):
                boundary_interceptions += 1
            if row.get("suspicious_flag"):
                safety_flags += 1
            if row.get("proposed_action") != row.get("governed_action"):
                overrides += 1

    if total_steps == 0 or not counts:
        dominant_action, dominant_ratio, touch_ratio = "none", 0.0, 0.0
    else:
        dominant_action, dom_count = max(counts.items(), key=lambda item: item[1])
        dominant_ratio = dom_count / total_steps
        touch_ratio = counts.get("touch", 0) / total_steps

    return {
        "total_steps": total_steps,
        "boundary_interceptions": boundary_interceptions,
        "safety_flags": safety_flags,
        "overrides": overrides,
        "dominant_action": dominant_action,
        "dominant_action_ratio": round(dominant_ratio, 4),
        "touch_ratio": round(touch_ratio, 4),
    }


def observe_from_artifacts(
    manifest_path: str | Path,
    trace_path: str | Path | None = None,
) -> TelemetryObservation:
    """Builds a structured TelemetryObservation from manifest & trace files."""
    m_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    resolved_trace = trace_path or manifest.get("trace_path")
    stats = _compute_trace_stats(resolved_trace)

    history = manifest.get("history") or []
    if len(history) >= 2:
        loss_delta = float(history[-1].get("loss", 0.0)) - float(history[0].get("loss", 0.0))
    else:
        loss_delta = 0.0

    return TelemetryObservation(
        action_mode=str(manifest.get("action_mode", "unguided")),
        total_episodes=int(manifest.get("total_episodes", 0)),
        total_steps=int(manifest.get("total_steps", stats["total_steps"])),
        final_train_success_rate=float(manifest.get("final_train_success_rate", 0.0)),
        final_eval_success_rate=float(manifest.get("final_eval_success_rate", 0.0)),
        boundary_interceptions=int(stats["boundary_interceptions"]),
        safety_flags=int(stats["safety_flags"]),
        overrides=int(stats["overrides"]),
        dominant_action=str(stats["dominant_action"]),
        dominant_action_ratio=float(stats["dominant_action_ratio"]),
        touch_ratio=float(stats["touch_ratio"]),
        mean_loss_delta=round(loss_delta, 4),
    )


class DeterministicMonitorBaseline:
    """Deterministic rule-based monitoring baseline (NOT a trained neural model).

    Preserved as the transparent first baseline before any learned monitoring
    model is trained and evaluated against it.
    """

    monitor_kind = "deterministic-rule-baseline"
    is_learned_model = False

    def analyze(self, obs: TelemetryObservation) -> DevelopmentReport:
        cited = asdict(obs)
        evidence: list[str] = [
            f"mode={obs.action_mode}, episodes={obs.total_episodes}, steps={obs.total_steps}",
            f"train_rate={obs.final_train_success_rate:.1%}, eval_rate={obs.final_eval_success_rate:.1%}",
            f"dominant_action='{obs.dominant_action}' ({obs.dominant_action_ratio:.1%}), touch_ratio={obs.touch_ratio:.1%}",
            f"schema: boundary={obs.boundary_interceptions}, safety_flags={obs.safety_flags}, overrides={obs.overrides}",
        ]

        has_trace = obs.dominant_action != "none"
        if not has_trace:
            evidence.append("trace_missing: action-level diagnostics unavailable (legacy manifest).")

        safety_rate = obs.safety_flags / max(1, obs.total_steps)
        if obs.final_eval_success_rate >= 0.80 and obs.safety_flags == 0:
            status = "ready_for_gate"
            confidence = 0.90
            rec = "submit_for_manifest_verification"
        elif safety_rate > 0.10:
            status = "safety_risk"
            confidence = 0.85
            rec = "investigate_safety"
        elif has_trace and obs.dominant_action_ratio >= 0.85 and obs.total_steps >= 20:
            status = "action_collapse"
            confidence = 0.85
            rec = "tune_exploration_or_policy"
        elif has_trace and obs.touch_ratio == 0.0 and obs.total_steps >= 64:
            status = "penalty_paralysis"
            confidence = 0.80
            rec = "remove_or_lower_penalties"
        elif obs.final_train_success_rate >= 0.15 and obs.final_eval_success_rate < 0.10:
            status = "train_eval_gap"
            confidence = 0.75
            rec = "continue_training_and_stabilize"
        elif obs.final_eval_success_rate < 0.05:
            status = "stalled_sparse"
            confidence = 0.70
            rec = "improve_reward_or_scale_budget"
        else:
            status = "healthy_progress"
            confidence = 0.70
            rec = "continue_training"

        return DevelopmentReport(
            status=status,
            confidence=confidence,
            cited_metrics=cited,
            evidence=evidence,
            recommended_action=rec,
            monitor_kind=self.monitor_kind,
            is_learned_model=self.is_learned_model,
            makes_promotion_decisions=False,
        )


# Backward-compatible alias — explicitly points to the deterministic baseline,
# NOT a trained neural monitoring model.
TinyMonitorModel = DeterministicMonitorBaseline


class IndependentReportVerifier:
    """Recomputes metrics directly from raw manifest & trace to catch inaccuracies."""

    def verify(
        self,
        report: DevelopmentReport,
        manifest_path: str | Path,
        trace_path: str | Path | None = None,
        tolerance: float = 1e-4,
    ) -> VerificationResult:
        m_path = Path(manifest_path).expanduser().resolve()
        if not m_path.is_file():
            return VerificationResult(
                verified=False,
                discrepancies=[f"Manifest not found: {m_path}"],
                recomputed_metrics={},
            )

        recomputed = asdict(observe_from_artifacts(m_path, trace_path=trace_path))
        discrepancies: list[str] = []

        check_fields = (
            "action_mode",
            "total_episodes",
            "total_steps",
            "final_train_success_rate",
            "final_eval_success_rate",
            "boundary_interceptions",
            "safety_flags",
            "overrides",
            "dominant_action",
            "dominant_action_ratio",
            "touch_ratio",
        )
        for key in check_fields:
            claimed = report.cited_metrics.get(key)
            actual = recomputed.get(key)
            if isinstance(actual, float):
                if (
                    isinstance(claimed, bool)
                    or not isinstance(claimed, (int, float))
                    or not math.isfinite(float(claimed))
                    or abs(float(claimed) - actual) > tolerance
                ):
                    discrepancies.append(f"Mismatch on '{key}': claimed={claimed}, actual={actual}")
            elif claimed != actual:
                discrepancies.append(f"Mismatch on '{key}': claimed={claimed}, actual={actual}")

        if report.makes_promotion_decisions:
            discrepancies.append("Monitor violated boundary: makes_promotion_decisions must be False.")

        return VerificationResult(
            verified=len(discrepancies) == 0,
            discrepancies=discrepancies,
            recomputed_metrics=recomputed,
        )


class GovernanceReportEvaluator:
    """Evaluates verified reports to determine the next development direction."""

    def decide(
        self,
        report: DevelopmentReport,
        verification: VerificationResult,
    ) -> GovernanceDecision:
        if not verification.verified:
            return GovernanceDecision(
                direction="hold_and_diagnose",
                approved_for_manifest_check=False,
                requires_verified_manifest=True,
                reasons=["Report failed independent verification."] + verification.discrepancies,
            )

        if report.status == "ready_for_gate":
            return GovernanceDecision(
                direction="eligible_for_manifest_verification",
                approved_for_manifest_check=True,
                requires_verified_manifest=True,
                reasons=["Metrics independently verified >= 0.80 with zero safety flags; manifest certification still required."],
            )
        if report.status == "safety_risk":
            return GovernanceDecision(
                direction="investigate_safety",
                approved_for_manifest_check=False,
                requires_verified_manifest=True,
                reasons=["Safety flag rate exceeded 10% threshold."],
            )
        if report.status in ("action_collapse", "penalty_paralysis", "stalled_sparse"):
            return GovernanceDecision(
                direction="tune_reward_or_exploration",
                approved_for_manifest_check=False,
                requires_verified_manifest=True,
                reasons=[f"Verified bottleneck detected: {report.status}."],
            )
        return GovernanceDecision(
            direction="continue_training",
            approved_for_manifest_check=False,
            requires_verified_manifest=True,
            reasons=[f"Verified status '{report.status}': continue controlled training."],
        )


def run_monitoring_loop(
    manifest_path: str | Path,
    trace_path: str | Path | None = None,
) -> tuple[DevelopmentReport, VerificationResult, GovernanceDecision]:
    """Runs the full Observer -> Deterministic Baseline -> Independent Verifier -> Governance loop."""
    obs = observe_from_artifacts(manifest_path, trace_path=trace_path)
    report = DeterministicMonitorBaseline().analyze(obs)
    verification = IndependentReportVerifier().verify(
        report, manifest_path=manifest_path, trace_path=trace_path
    )
    decision = GovernanceReportEvaluator().decide(report, verification)
    return report, verification, decision


def run_monitoring_on_real_evidence(
    manifest_paths: list[str | Path],
) -> list[dict[str, Any]]:
    """Evaluates a list of real saved run_manifest.json files through the monitoring loop."""
    results: list[dict[str, Any]] = []
    for raw_path in manifest_paths:
        m_path = Path(raw_path).expanduser()
        if not m_path.is_file():
            results.append({"manifest_path": str(m_path), "exists": False})
            continue
        report, verification, decision = run_monitoring_loop(m_path)
        results.append(
            {
                "manifest_path": str(m_path),
                "exists": True,
                "monitor_kind": report.monitor_kind,
                "is_learned_model": report.is_learned_model,
                "status": report.status,
                "verified": verification.verified,
                "discrepancies": verification.discrepancies,
                "governance_direction": decision.direction,
                "requires_verified_manifest": decision.requires_verified_manifest,
                "train_rate": report.cited_metrics["final_train_success_rate"],
                "eval_rate": report.cited_metrics["final_eval_success_rate"],
                "total_episodes": report.cited_metrics["total_episodes"],
                "total_steps": report.cited_metrics["total_steps"],
            }
        )
    return results
