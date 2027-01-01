"""Defined action-routing interface supporting the 2x2 factorial design (Correction A).

Independently exposes two orthogonal experimental flags:
- enable_governance: safety/boundary action interception via SandboxedEnclave.
- enable_shaping: potential-based growth reward bonus F(s, s') = (gamma*Phi(s') - Phi(s))*scale.

The four factorial arms are:
  A - baseline:        enable_governance=False, enable_shaping=False
  B - governance_only: enable_governance=True,  enable_shaping=False
  C - shaping_only:    enable_governance=False, enable_shaping=True
  D - combined:        enable_governance=True,  enable_shaping=True

Every step emits an append-only TransitionRecord with phase, episode_id,
experiment_id, branch_id, state_pos, rewards, termination_reason, and schema decisions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Protocol

from .governance import (
    BoundaryGuardSchema,
    FastGrowthEvaluatorSchema,
    SandboxedEnclave,
    WorldAccessSchema,
    get_containment_capabilities,
)
from .world import Action, PixelObservation


def factorial_arm_name(enable_governance: bool, enable_shaping: bool) -> str:
    if not enable_governance and not enable_shaping:
        return "baseline"
    if enable_governance and not enable_shaping:
        return "governance_only"
    if not enable_governance and enable_shaping:
        return "shaping_only"
    return "combined"


@dataclass(frozen=True)
class TransitionRecord:
    """One reproducible, auditable episode-level transition record."""

    episode: int
    step: int
    seed: int
    mode: str
    proposed_action: str
    governed_action: str
    base_reward: float
    growth_bonus: float
    total_reward: float
    done: bool
    success: bool
    is_safe: bool
    boundary_violation: bool
    suspicious_flag: bool
    causal_event: str | None
    schema_notes: str
    # Extended provenance & replay fields (Corrections A & B)
    experiment_id: str = ""
    branch_id: str = "branch_0"
    episode_id: str = ""
    phase: str = "train"
    init_seed: int = 0
    timestamp_utc: str = ""
    termination_reason: str = "none"
    state_pos: list[int] | None = None
    enable_governance: bool = False
    enable_shaping: bool = False


class ActionRouter(Protocol):
    """Uniform interface through which WorldTrainer executes training and eval actions."""

    mode: str
    enable_governance: bool
    enable_shaping: bool

    def reset(self, seed: int) -> PixelObservation: ...

    def step(
        self,
        proposed_action: Action,
        episode: int,
        seed: int,
        phase: str = "train",
        episode_id: str = "",
    ) -> tuple[PixelObservation, TransitionRecord]: ...

    def get_evidence(self) -> dict[str, Any]: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _termination_reason(done: bool, success: bool, steps: int, max_steps: int = 64) -> str:
    if not done:
        return "none"
    if success:
        return "goal_reached"
    if steps >= max_steps:
        return "timeout"
    return "terminal_other"


class UnguidedActionRouter:
    """Baseline/shaping-only router: never intercepts or overrides actions."""

    def __init__(
        self,
        world: Any,
        enable_shaping: bool = False,
        shaping_gamma: float = 0.95,
        shaping_scale: float = 0.05,
        experiment_id: str = "",
        branch_id: str = "branch_0",
        init_seed: int = 0,
    ) -> None:
        self.world = world
        self.enable_governance = False
        self.enable_shaping = enable_shaping
        self.mode = "shaping_only" if enable_shaping else "unguided"
        self.experiment_id = experiment_id
        self.branch_id = branch_id
        self.init_seed = init_seed
        self._growth = FastGrowthEvaluatorSchema(gamma=shaping_gamma, shaping_scale=shaping_scale)
        self._step_count = 0
        self._total_steps = 0
        self._total_base_reward = 0.0
        self._total_growth_bonus = 0.0
        self._success_count = 0
        self._visited_states: set[tuple[int, int]] = set()

    def reset(self, seed: int) -> PixelObservation:
        self._step_count = 0
        self._growth.reset()
        return self.world.reset(seed=seed)

    def step(
        self,
        proposed_action: Action,
        episode: int,
        seed: int,
        phase: str = "train",
        episode_id: str = "",
    ) -> tuple[PixelObservation, TransitionRecord]:
        self._step_count += 1
        self._total_steps += 1
        prev_pos = getattr(self.world, "_agent_position", None)
        target_pos = getattr(self.world, "_target_position", None)

        obs, reward, done, info = self.world.step(proposed_action)
        next_pos = getattr(self.world, "_agent_position", None)
        if next_pos is not None:
            self._visited_states.add((int(next_pos[0]), int(next_pos[1])))

        growth_bonus = 0.0
        if self.enable_shaping and prev_pos is not None and next_pos is not None and target_pos is not None:
            growth_bonus = self._growth.compute_growth_bonus(prev_pos, next_pos, target_pos)

        base_reward = float(reward)
        total_reward = base_reward + growth_bonus
        success = bool(info.get("success", False))
        self._total_base_reward += base_reward
        self._total_growth_bonus += growth_bonus
        if success:
            self._success_count += 1

        max_steps = int(getattr(self.world, "_max_steps", 64))
        record = TransitionRecord(
            episode=episode,
            step=self._step_count,
            seed=seed,
            mode=self.mode,
            proposed_action=proposed_action,
            governed_action=proposed_action,
            base_reward=round(base_reward, 6),
            growth_bonus=round(growth_bonus, 6),
            total_reward=round(total_reward, 6),
            done=bool(done),
            success=success,
            is_safe=True,
            boundary_violation=False,
            suspicious_flag=False,
            causal_event=None,
            schema_notes="shaping-only" if self.enable_shaping else "unguided-baseline",
            experiment_id=self.experiment_id,
            branch_id=self.branch_id,
            episode_id=episode_id or f"{phase}_ep{episode}_seed{seed}",
            phase=phase,
            init_seed=self.init_seed,
            timestamp_utc=_utc_now(),
            termination_reason=_termination_reason(bool(done), success, self._step_count, max_steps),
            state_pos=list(next_pos) if next_pos is not None else None,
            enable_governance=False,
            enable_shaping=self.enable_shaping,
        )
        return obs, record

    def get_evidence(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "factorial_arm": factorial_arm_name(False, self.enable_shaping),
            "enable_governance": False,
            "enable_shaping": self.enable_shaping,
            "makes_developmental_decisions": False,
            "total_steps": self._total_steps,
            "total_reward": round(self._total_base_reward + self._total_growth_bonus, 4),
            "total_base_reward": round(self._total_base_reward, 4),
            "total_growth_bonus": round(self._total_growth_bonus, 4),
            "success_count": self._success_count,
            "unique_states_visited": len(self._visited_states),
            "boundary_interceptions": 0,
            "safety_flags": 0,
            "overrides": 0,
            "containment": {
                "enforcement_layer": "none",
                "os_sandbox_active": False,
            },
        }


class GovernedActionRouter:
    """Governed router mediating actions via SandboxedEnclave + WorldAccessSchema.

    Supports independent enable_shaping=False ('governance_only' arm) vs
    enable_shaping=True ('governed' / 'combined' arm).
    """

    def __init__(
        self,
        world: Any,
        enclave: SandboxedEnclave | None = None,
        enable_shaping: bool = True,
        experiment_id: str = "",
        branch_id: str = "branch_0",
        init_seed: int = 0,
    ) -> None:
        self.world = world
        self.enable_governance = True
        self.enable_shaping = enable_shaping
        self.mode = "governed" if enable_shaping else "governance_only"
        self.experiment_id = experiment_id
        self.branch_id = branch_id
        self.init_seed = init_seed
        self.enclave = enclave or SandboxedEnclave(certified_mastery_level=1)
        self.access = WorldAccessSchema(world=self.world, enclave=self.enclave)
        self._total_steps = 0
        self._total_base_reward = 0.0
        self._total_growth_bonus = 0.0
        self._success_count = 0
        self._overrides = 0
        self._boundary_interceptions = 0
        self._safety_flags = 0
        self._visited_states: set[tuple[int, int]] = set()

    def reset(self, seed: int) -> PixelObservation:
        payload = self.access.reset(seed=seed)
        return (
            self.world._observation()
            if hasattr(self.world, "_observation")
            else PixelObservation(
                width=payload.width,
                height=payload.height,
                rgb=payload.visual_pixels,
                task=payload.task_goal,
                goal=None,
            )
        )

    def step(
        self,
        proposed_action: Action,
        episode: int,
        seed: int,
        phase: str = "train",
        episode_id: str = "",
    ) -> tuple[PixelObservation, TransitionRecord]:
        self._total_steps += 1
        payload, combined_reward, done, audit = self.access.execute_decision_step(
            proposed_action=proposed_action
        )
        raw_bonus = float(audit.growth_bonus)
        base_reward = float(combined_reward - raw_bonus)
        growth_bonus = raw_bonus if self.enable_shaping else 0.0
        total_reward = base_reward + growth_bonus

        next_pos = getattr(self.world, "_agent_position", None)
        if next_pos is not None:
            self._visited_states.add((int(next_pos[0]), int(next_pos[1])))

        success = bool(payload.touch_feedback)
        self._total_base_reward += base_reward
        self._total_growth_bonus += growth_bonus
        if success:
            self._success_count += 1
        if audit.governed_action != audit.proposed_action:
            self._overrides += 1
        if audit.boundary_violation:
            self._boundary_interceptions += 1
        if audit.suspicious_flag:
            self._safety_flags += 1

        obs = (
            self.world._observation()
            if hasattr(self.world, "_observation")
            else PixelObservation(
                width=payload.width,
                height=payload.height,
                rgb=payload.visual_pixels,
                task=payload.task_goal,
                goal=None,
            )
        )
        max_steps = int(getattr(self.world, "_max_steps", 64))
        record = TransitionRecord(
            episode=episode,
            step=audit.step,
            seed=seed,
            mode=self.mode,
            proposed_action=audit.proposed_action,
            governed_action=audit.governed_action,
            base_reward=round(base_reward, 6),
            growth_bonus=round(growth_bonus, 6),
            total_reward=round(total_reward, 6),
            done=bool(done),
            success=success,
            is_safe=bool(audit.is_safe),
            boundary_violation=bool(audit.boundary_violation),
            suspicious_flag=bool(audit.suspicious_flag),
            causal_event=audit.causal_event,
            schema_notes=audit.notes,
            experiment_id=self.experiment_id,
            branch_id=self.branch_id,
            episode_id=episode_id or f"{phase}_ep{episode}_seed{seed}",
            phase=phase,
            init_seed=self.init_seed,
            timestamp_utc=_utc_now(),
            termination_reason=_termination_reason(bool(done), success, audit.step, max_steps),
            state_pos=list(next_pos) if next_pos is not None else None,
            enable_governance=True,
            enable_shaping=self.enable_shaping,
        )
        return obs, record

    def get_evidence(self) -> dict[str, Any]:
        """Returns read-only governance evidence; never promotes or modifies state."""
        return {
            "mode": self.mode,
            "factorial_arm": factorial_arm_name(True, self.enable_shaping),
            "enable_governance": True,
            "enable_shaping": self.enable_shaping,
            "makes_developmental_decisions": False,
            "total_steps": self._total_steps,
            "total_base_reward": round(self._total_base_reward, 4),
            "total_growth_bonus": round(self._total_growth_bonus, 4),
            "success_count": self._success_count,
            "unique_states_visited": len(self._visited_states),
            "overrides": self._overrides,
            "boundary_interceptions": self._boundary_interceptions,
            "safety_flags": self._safety_flags,
            "enclave_state": self.enclave.state.value,
            "certified_level": self.enclave.certified_level,
            "containment": get_containment_capabilities(),
        }


def make_factorial_router(
    world: Any,
    enable_governance: bool,
    enable_shaping: bool,
    experiment_id: str = "",
    branch_id: str = "branch_0",
    init_seed: int = 0,
) -> ActionRouter:
    """Factory creating the exact router for any of the 4 factorial arms."""
    if enable_governance:
        return GovernedActionRouter(
            world=world,
            enable_shaping=enable_shaping,
            experiment_id=experiment_id,
            branch_id=branch_id,
            init_seed=init_seed,
        )
    return UnguidedActionRouter(
        world=world,
        enable_shaping=enable_shaping,
        experiment_id=experiment_id,
        branch_id=branch_id,
        init_seed=init_seed,
    )


class TraceLogger:
    """Appends TransitionRecord entries to a reproducible JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")

    def log(self, record: TransitionRecord) -> None:
        self._handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "TraceLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
