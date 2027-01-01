"""Defined action-routing interface separating unguided and governed training.

Routes every training action through a uniform ActionRouter contract so:
- UnguidedActionRouter preserves an untouched baseline for comparison.
- GovernedActionRouter enforces SandboxedEnclave + WorldAccessSchema checks.
- Every step records proposed_action, governed_action, rewards, outcomes, and
  schema decisions in a reproducible JSONL trace.
- Evidence reporting is strictly read-only: monitoring reports telemetry and
  never makes developmental decisions (no auto-promotion, no auto-export).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Protocol

from .governance import SandboxedEnclave, WorldAccessSchema, get_containment_capabilities
from .world import Action, PixelObservation


@dataclass(frozen=True)
class TransitionRecord:
    """One reproducible, auditable training transition."""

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


class ActionRouter(Protocol):
    """Uniform interface through which WorldTrainer executes training actions."""

    mode: str

    def reset(self, seed: int) -> PixelObservation: ...

    def step(
        self, proposed_action: Action, episode: int, seed: int
    ) -> tuple[PixelObservation, TransitionRecord]: ...

    def get_evidence(self) -> dict[str, Any]: ...


class UnguidedActionRouter:
    """Baseline router: executes proposed actions directly without governance."""

    mode = "unguided"

    def __init__(self, world: Any) -> None:
        self.world = world
        self._step_count = 0
        self._total_steps = 0
        self._total_reward = 0.0
        self._success_count = 0

    def reset(self, seed: int) -> PixelObservation:
        self._step_count = 0
        return self.world.reset(seed=seed)

    def step(
        self, proposed_action: Action, episode: int, seed: int
    ) -> tuple[PixelObservation, TransitionRecord]:
        self._step_count += 1
        self._total_steps += 1
        obs, reward, done, info = self.world.step(proposed_action)
        success = bool(info.get("success", False))
        self._total_reward += float(reward)
        if success:
            self._success_count += 1
        record = TransitionRecord(
            episode=episode,
            step=self._step_count,
            seed=seed,
            mode=self.mode,
            proposed_action=proposed_action,
            governed_action=proposed_action,
            base_reward=float(reward),
            growth_bonus=0.0,
            total_reward=float(reward),
            done=bool(done),
            success=success,
            is_safe=True,
            boundary_violation=False,
            suspicious_flag=False,
            causal_event=None,
            schema_notes="unguided-baseline",
        )
        return obs, record

    def get_evidence(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "makes_developmental_decisions": False,
            "total_steps": self._total_steps,
            "total_reward": round(self._total_reward, 4),
            "success_count": self._success_count,
            "boundary_interceptions": 0,
            "safety_flags": 0,
            "overrides": 0,
            "containment": {
                "enforcement_layer": "none",
                "os_sandbox_active": False,
            },
        }


class GovernedActionRouter:
    """Governed router: mediates every action via SandboxedEnclave + WorldAccessSchema."""

    mode = "governed"

    def __init__(self, world: Any, enclave: SandboxedEnclave | None = None) -> None:
        self.world = world
        self.enclave = enclave or SandboxedEnclave(certified_mastery_level=1)
        self.access = WorldAccessSchema(world=self.world, enclave=self.enclave)
        self._last_obs: PixelObservation | None = None
        self._total_steps = 0
        self._total_base_reward = 0.0
        self._total_growth_bonus = 0.0
        self._success_count = 0
        self._overrides = 0
        self._boundary_interceptions = 0
        self._safety_flags = 0

    def reset(self, seed: int) -> PixelObservation:
        payload = self.access.reset(seed=seed)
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
        self._last_obs = obs
        return obs

    def step(
        self, proposed_action: Action, episode: int, seed: int
    ) -> tuple[PixelObservation, TransitionRecord]:
        self._total_steps += 1
        payload, total_reward, done, audit = self.access.execute_decision_step(
            proposed_action=proposed_action
        )
        base_reward = float(total_reward - audit.growth_bonus)
        growth_bonus = float(audit.growth_bonus)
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
        self._last_obs = obs
        record = TransitionRecord(
            episode=episode,
            step=audit.step,
            seed=seed,
            mode=self.mode,
            proposed_action=audit.proposed_action,
            governed_action=audit.governed_action,
            base_reward=round(base_reward, 6),
            growth_bonus=round(growth_bonus, 6),
            total_reward=round(float(total_reward), 6),
            done=bool(done),
            success=success,
            is_safe=bool(audit.is_safe),
            boundary_violation=bool(audit.boundary_violation),
            suspicious_flag=bool(audit.suspicious_flag),
            causal_event=audit.causal_event,
            schema_notes=audit.notes,
        )
        return obs, record

    def get_evidence(self) -> dict[str, Any]:
        """Returns read-only governance evidence; never promotes or modifies state."""
        return {
            "mode": self.mode,
            "makes_developmental_decisions": False,
            "total_steps": self._total_steps,
            "total_base_reward": round(self._total_base_reward, 4),
            "total_growth_bonus": round(self._total_growth_bonus, 4),
            "success_count": self._success_count,
            "overrides": self._overrides,
            "boundary_interceptions": self._boundary_interceptions,
            "safety_flags": self._safety_flags,
            "enclave_state": self.enclave.state.value,
            "certified_level": self.enclave.certified_level,
            "containment": get_containment_capabilities(),
        }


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
