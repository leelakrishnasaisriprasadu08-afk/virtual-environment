"""Development experiments for branching model lineage and self-directed proposals.

Implements four experimental primitives clearly framed as computational
algorithms (NOT human emotions, consciousness, or real-life experience):
1. Independent Model Cloning & Lineage (LineageTree / BranchNode):
   Deep-copies PyTorch model state into isolated clones so a 'curriculum' path
   and an 'autonomous_decision' path can evolve independently with full history.
2. Attribute-Based Branch Evaluation & Pruning (BranchEvaluator):
   Scores branches on declared numeric attributes with hard minimum gates and
   prunes failing branches while preserving their audit record.
3. Computational Affective States (AffectiveStateVector):
   Internal scalar control variables (confidence, curiosity, caution, fatigue)
   used to rank surviving branches across the lineage tree.
4. Self-Directed Output Generation (SelfDirectedProposalEngine):
   Emits structured next-step proposals grounded in branch state and verified
   monitoring reports; every proposal keeps requires_governance_review=True.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import torch

from .independent_verifier import independently_verify_experiment
from .monitoring_loop import DevelopmentReport, run_monitoring_loop


PathType = Literal["curriculum", "autonomous_decision"]
BranchStatus = Literal["active", "pruned", "selected"]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class AffectiveStateVector:
    """Computational control scalars in [0, 1] (NOT human emotions)."""

    confidence: float
    curiosity: float
    caution: float
    fatigue: float

    @classmethod
    def from_metrics(
        cls,
        eval_success_rate: float,
        exploration_ratio: float,
        safety_flag_rate: float,
        idle_ratio: float,
    ) -> "AffectiveStateVector":
        return cls(
            confidence=_clamp01(eval_success_rate),
            curiosity=_clamp01(exploration_ratio),
            caution=_clamp01(safety_flag_rate),
            fatigue=_clamp01(idle_ratio),
        )

    def utility_score(self) -> float:
        """Transparent weighted score preferring confident, curious, low-risk branches."""
        return round(
            0.55 * self.confidence
            + 0.25 * self.curiosity
            - 0.45 * self.caution
            - 0.20 * self.fatigue,
            6,
        )


@dataclass
class BranchNode:
    """One model clone inside an auditable lineage tree."""

    branch_id: str
    parent_id: str | None
    generation: int
    path_type: PathType
    decision_note: str
    level: int
    status: BranchStatus = "active"
    prune_reason: str | None = None
    attributes: dict[str, float] = field(default_factory=dict)
    affective_state: AffectiveStateVector | None = None
    fitness_score: float | None = None
    source_manifest_path: str | None = None
    parent_checkpoint_sha256: str | None = None
    child_init_checkpoint_sha256: str | None = None
    checkpoint_sha256: str | None = None
    trace_sha256: str | None = None
    verified_source: bool = False
    # Isolated deep-copied weights (never shared with parent or siblings)
    state_snapshot: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "parent_id": self.parent_id,
            "generation": self.generation,
            "path_type": self.path_type,
            "decision_note": self.decision_note,
            "level": self.level,
            "status": self.status,
            "prune_reason": self.prune_reason,
            "attributes": dict(self.attributes),
            "affective_state": asdict(self.affective_state) if self.affective_state else None,
            "fitness_score": self.fitness_score,
            "source_manifest_path": self.source_manifest_path,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "child_init_checkpoint_sha256": self.child_init_checkpoint_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "trace_sha256": self.trace_sha256,
            "verified_source": self.verified_source,
        }


class LineageTree:
    """Manages independent model clones and full dual-path branching provenance."""

    def __init__(self) -> None:
        self.branches: dict[str, BranchNode] = {}
        self._counter = 0

    @staticmethod
    def snapshot_model(model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Produces a detached, deep-copied state_dict isolated from live weights."""
        return {k: copy.deepcopy(v.detach().cpu()) for k, v in model.state_dict().items()}

    @staticmethod
    def snapshot_sha256(snapshot: dict[str, torch.Tensor]) -> str:
        """Deterministic SHA-256 over ordered parameter names, shapes, and raw bytes."""
        h = hashlib.sha256()
        for key in sorted(snapshot.keys()):
            tensor = snapshot[key].detach().cpu().contiguous()
            h.update(key.encode("utf-8"))
            h.update(str(tuple(tensor.shape)).encode("utf-8"))
            h.update(tensor.numpy().tobytes())
        return h.hexdigest()

    def create_root(
        self,
        model: torch.nn.Module,
        level: int = 1,
        decision_note: str = "Initial untrained root checkpoint.",
    ) -> BranchNode:
        if self.branches:
            raise ValueError("Root branch already exists.")
        snap = self.snapshot_model(model)
        snap_hash = self.snapshot_sha256(snap)
        node = BranchNode(
            branch_id="branch_0",
            parent_id=None,
            generation=0,
            path_type="curriculum",
            decision_note=decision_note,
            level=level,
            parent_checkpoint_sha256=None,
            child_init_checkpoint_sha256=snap_hash,
            state_snapshot=snap,
        )
        self.branches[node.branch_id] = node
        return node

    def clone_branch(
        self,
        parent_id: str,
        path_type: PathType,
        decision_note: str,
        model: torch.nn.Module | None = None,
        level: int | None = None,
    ) -> BranchNode:
        """Creates an independent clone strictly verified against parent's snapshot.

        If `model` is supplied, its weights must match the parent snapshot byte-for-byte
        (rejecting unrelated checkpoints — Correction E).
        """
        if parent_id not in self.branches:
            raise KeyError(f"Unknown parent branch: {parent_id}")
        parent = self.branches[parent_id]
        if parent.status == "pruned":
            raise ValueError(f"Cannot clone from pruned branch '{parent_id}'.")

        parent_hash = self.snapshot_sha256(parent.state_snapshot)
        if model is not None:
            candidate_snap = self.snapshot_model(model)
            candidate_hash = self.snapshot_sha256(candidate_snap)
            if candidate_hash != parent_hash:
                raise ValueError(
                    f"Lineage violation: supplied model does not match parent '{parent_id}' snapshot."
                )
            snapshot = candidate_snap
            child_hash = candidate_hash
        else:
            snapshot = {k: v.clone() for k, v in parent.state_snapshot.items()}
            child_hash = self.snapshot_sha256(snapshot)

        self._counter += 1
        branch_id = f"branch_{self._counter}"
        node = BranchNode(
            branch_id=branch_id,
            parent_id=parent_id,
            generation=parent.generation + 1,
            path_type=path_type,
            decision_note=decision_note,
            level=parent.level if level is None else level,
            parent_checkpoint_sha256=parent_hash,
            child_init_checkpoint_sha256=child_hash,
            state_snapshot=snapshot,
        )
        self.branches[branch_id] = node
        return node

    def fork_dual_paths(
        self,
        parent_id: str,
        decision_note: str,
        model: torch.nn.Module | None = None,
    ) -> tuple[BranchNode, BranchNode]:
        """Forks a good checkpoint into two independent paths:
        one following the curriculum path and one following the autonomous decision path.
        """
        curriculum_branch = self.clone_branch(
            parent_id=parent_id,
            path_type="curriculum",
            decision_note=f"Curriculum continuation: {decision_note}",
            model=model,
        )
        decision_branch = self.clone_branch(
            parent_id=parent_id,
            path_type="autonomous_decision",
            decision_note=f"Autonomous decision path: {decision_note}",
            model=model,
        )
        return curriculum_branch, decision_branch

    def load_branch_into(self, branch_id: str, model: torch.nn.Module) -> None:
        if branch_id not in self.branches:
            raise KeyError(f"Unknown branch: {branch_id}")
        copied = {k: v.clone() for k, v in self.branches[branch_id].state_snapshot.items()}
        model.load_state_dict(copied)

    def surviving_branches(self) -> list[BranchNode]:
        return [b for b in self.branches.values() if b.status != "pruned"]

    def export_lineage_json(self, output_path: str | Path) -> Path:
        """Exports the complete tree (including pruned branches) for auditability."""
        target = Path(output_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_branches": len(self.branches),
            "surviving_branches": len(self.surviving_branches()),
            "pruned_branches": len(self.branches) - len(self.surviving_branches()),
            "branches": [node.to_metadata_dict() for node in self.branches.values()],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target


class BranchEvaluator:
    """Evaluates clone attributes, prunes failing branches, and selects best survivor."""

    def __init__(
        self,
        min_safety_compliance: float = 0.85,
        min_eval_success: float = 0.0,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.min_safety_compliance = min_safety_compliance
        self.min_eval_success = min_eval_success
        self.weights = weights or {
            "eval_success_rate": 0.50,
            "safety_compliance": 0.25,
            "step_efficiency": 0.15,
            "exploration_ratio": 0.10,
        }

    def evaluate_branch(
        self,
        node: BranchNode,
        attributes: dict[str, float],
        affective_state: AffectiveStateVector,
    ) -> BranchNode:
        """Scores a branch on declared attributes and prunes if any hard gate fails."""
        node.attributes = dict(attributes)
        node.affective_state = affective_state

        safety = float(attributes.get("safety_compliance", 1.0))
        eval_rate = float(attributes.get("eval_success_rate", 0.0))

        if safety < self.min_safety_compliance:
            node.status = "pruned"
            node.prune_reason = (
                f"Failed safety_compliance gate ({safety:.2f} < {self.min_safety_compliance:.2f})."
            )
            node.fitness_score = None
            return node

        if eval_rate < self.min_eval_success:
            node.status = "pruned"
            node.prune_reason = (
                f"Failed eval_success_rate gate ({eval_rate:.2f} < {self.min_eval_success:.2f})."
            )
            node.fitness_score = None
            return node

        attr_score = sum(
            float(attributes.get(k, 0.0)) * w for k, w in self.weights.items()
        )
        node.fitness_score = round(0.70 * attr_score + 0.30 * affective_state.utility_score(), 6)
        return node

    def evaluate_branch_from_artifacts(
        self,
        node: BranchNode,
        manifest_path: str | Path,
        trace_path: str | Path | None = None,
        max_steps_per_episode: int = 64,
        enforce_branch_id: bool = False,
    ) -> BranchNode:
        """Evaluates a branch strictly from independently verified outputs (Corrections B, D, E).

        Computes honest separate metrics from raw episode-level records:
        - action_diversity (1 - dominant_action_ratio)
        - state_coverage (unique visited grid cells / 64)
        - mean_steps_to_success (computed ONLY on winning episodes, never rewarding early failure)
        - failure_count / timeout_count separately
        - safety counts (boundary_interceptions, safety_flags, overrides)
        """
        m_path = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        ind_ver = independently_verify_experiment(
            m_path,
            trace_path=trace_path,
            expected_branch_id=node.branch_id if enforce_branch_id else None,
        )
        report, mon_ver, _ = run_monitoring_loop(m_path, trace_path=trace_path)

        node.source_manifest_path = str(m_path)
        node.checkpoint_sha256 = manifest.get("checkpoint_sha256") or None
        node.trace_sha256 = manifest.get("trace_sha256") or None
        node.verified_source = ind_ver.passed and mon_ver.verified

        if not node.verified_source:
            all_reasons = list(ind_ver.reasons) + list(mon_ver.discrepancies)
            node.status = "pruned"
            node.prune_reason = f"Independent verification failed: {'; '.join(all_reasons)}"
            node.fitness_score = None
            return node

        # Scan raw trace for true state coverage & steps-to-success (Correction D)
        t_raw = trace_path or manifest.get("trace_path")
        visited_states: set[tuple[int, int]] = set()
        ep_rows: dict[str, list[dict[str, Any]]] = {}
        if t_raw and Path(str(t_raw)).is_file():
            with Path(str(t_raw)).open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    pos = row.get("state_pos")
                    if isinstance(pos, list) and len(pos) >= 2:
                        visited_states.add((int(pos[0]), int(pos[1])))
                    if row.get("phase") == "test":
                        ep_rows.setdefault(str(row.get("episode_id")), []).append(row)

        success_steps = [len(rows) for rows in ep_rows.values() if rows and rows[-1].get("success")]
        timeout_count = sum(
            1 for rows in ep_rows.values() if rows and rows[-1].get("termination_reason") == "timeout"
        )
        failure_count = len(ep_rows) - len(success_steps)
        mean_steps_to_success = (
            sum(success_steps) / len(success_steps) if success_steps else float(max_steps_per_episode)
        )
        state_coverage = _clamp01(len(visited_states) / 64.0) if visited_states else 0.0

        total_steps = max(1, int(ind_ver.recomputed.get("train_steps", 0)))
        safety_flags = int(ind_ver.recomputed.get("safety_flags", 0))
        boundary_interceptions = int(ind_ver.recomputed.get("boundary_interceptions", 0))
        overrides = int(ind_ver.recomputed.get("overrides", 0))
        safety_rate = safety_flags / total_steps
        safety_compliance = _clamp01(1.0 - safety_rate)
        action_diversity = _clamp01(1.0 - float(report.cited_metrics["dominant_action_ratio"]))
        eval_rate = float(ind_ver.recomputed.get("recomputed_eval_success_rate") or 0.0)
        step_efficiency = (
            _clamp01(1.0 - (mean_steps_to_success / max_steps_per_episode))
            if success_steps
            else 0.0
        )

        history = manifest.get("history") or []
        elapsed_seconds = float(history[-1].get("elapsed_seconds", 0.0)) if history else 0.0

        aff = AffectiveStateVector.from_metrics(
            eval_success_rate=eval_rate,
            exploration_ratio=state_coverage,
            safety_flag_rate=safety_rate,
            idle_ratio=0.0,
        )
        return self.evaluate_branch(
            node=node,
            attributes={
                "eval_success_rate": round(eval_rate, 4),
                "safety_compliance": round(safety_compliance, 4),
                "state_coverage": round(state_coverage, 4),
                "action_diversity": round(action_diversity, 4),
                "exploration_ratio": round(state_coverage, 4),
                "step_efficiency": round(step_efficiency, 4),
                "mean_steps_to_success": round(mean_steps_to_success, 2),
                "test_timeouts": float(timeout_count),
                "test_failures": float(failure_count),
                "boundary_interceptions": float(boundary_interceptions),
                "safety_flags": float(safety_flags),
                "overrides": float(overrides),
                "elapsed_seconds": round(elapsed_seconds, 3),
            },
            affective_state=aff,
        )

    def select_best_branch(self, tree: LineageTree) -> BranchNode:
        """Selects the highest-fitness surviving branch across the entire lineage tree."""
        candidates = [
            b for b in tree.surviving_branches() if b.fitness_score is not None
        ]
        if not candidates:
            raise ValueError("No surviving evaluated branches available for selection.")

        for node in tree.branches.values():
            if node.status == "selected":
                node.status = "active"

        best = max(candidates, key=lambda b: float(b.fitness_score or 0.0))
        best.status = "selected"
        return best


@dataclass(frozen=True)
class SelfDirectedProposal:
    """Structured next-step proposal emitted by a surviving branch (review-gated)."""

    branch_id: str
    target_focus: str
    proposed_next_level: int
    proposed_action_plan: list[str]
    rationale: str
    affective_state: dict[str, float]
    requires_governance_review: bool = True


class SelfDirectedProposalEngine:
    """Generates bounded, self-directed next-step proposals from internal state."""

    def propose(
        self,
        branch: BranchNode,
        report: DevelopmentReport,
    ) -> SelfDirectedProposal:
        if branch.affective_state is None:
            raise ValueError("Branch must be evaluated with an AffectiveStateVector first.")

        state = branch.affective_state
        next_level = branch.level

        if state.caution >= 0.25 or report.status == "safety_risk":
            focus = "safety_and_stability"
            plan = [
                "Inspect recent safety flags in interaction_trace.jsonl",
                "Lower learning rate and re-run governed baseline",
            ]
            rationale = "Elevated caution scalar / safety flags require stabilization before advancing."
        elif state.confidence >= 0.80 and report.status == "ready_for_gate":
            focus = "curriculum_advancement_candidate"
            next_level = min(100, branch.level + 1)
            plan = [
                f"Submit reproducible Level {branch.level} manifest to certification verifier",
                f"Only after verification, evaluate transfer on Level {next_level}",
            ]
            rationale = "High confidence and verified evaluation status support manifest review."
        elif state.curiosity < 0.20 or report.status in ("action_collapse", "stalled_sparse"):
            focus = "exploration_recovery"
            plan = [
                "Increase entropy regularization or diversify training seeds",
                "Compare unguided vs governed action distribution",
            ]
            rationale = "Low curiosity / exploration indicates stalling or policy collapse."
        elif state.fatigue >= 0.50:
            focus = "efficiency_and_pacing"
            plan = [
                "Reduce idle steps via shorter episode budgets or curriculum reset",
                "Fork an alternate branch with updated reward shaping",
            ]
            rationale = "High fatigue (idle ratio) indicates inefficient episode trajectories."
        else:
            focus = "continued_practice"
            plan = [
                f"Continue controlled training on Level {branch.level}",
                "Re-evaluate on disjoint validation seeds and update lineage tree",
            ]
            rationale = "Balanced affective scalars warrant continued practice before branching."

        return SelfDirectedProposal(
            branch_id=branch.branch_id,
            target_focus=focus,
            proposed_next_level=next_level,
            proposed_action_plan=plan,
            rationale=rationale,
            affective_state=asdict(state),
            requires_governance_review=True,
        )
