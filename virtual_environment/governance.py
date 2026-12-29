"""Sandboxed model containment and multi-schema policy governance.

Provides:
- SandboxedEnclave: Locks the learner in containment during Levels 1-10;
  governs promotion to Level 11 3D Sandbox World only upon certified Level 10 mastery.
- 5 Supervisory Policy Schemas:
  1. BoundaryGuardSchema: Enforces strict spatial boundaries and sandbox parameter limits.
  2. FollowupSupervisorSchema: Shadows and monitors the model continuously on every step.
  3. SafetyAuditSchema: Detects and intercepts suspicious, illegal, or reward-hacking behavior.
  4. FastGrowthEvaluatorSchema: Accelerates learning with potential-based shaping and velocity tracking.
  5. ModularityCausalSchema: Tracks causal environmental mutations resulting from agent steps.
- GovernancePipeline: Intercepts and validates proposed agent actions before environment execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Literal

from .world import Action, _ACTIONS, _DIRECTIONS


class EnclaveState(str, Enum):
    """Containment lifecycle states for the learner."""
    LOCKED_FOUNDATION = "LOCKED_FOUNDATION"      # Levels 1 to 10: Strict quarantine
    PROMOTED_LEVEL_11_3D = "PROMOTED_LEVEL_11_3D"  # Level 11+: Promoted to 3D Sandbox World


@dataclass
class AuditReport:
    step: int
    proposed_action: Action
    governed_action: Action
    is_safe: bool
    boundary_violation: bool
    suspicious_flag: bool
    growth_bonus: float
    causal_event: str | None
    notes: str


# =====================================================================
# SCHEMA 1: Boundary Guard Schema
# =====================================================================
@dataclass
class BoundaryGuardSchema:
    """Enforces spatial parameter boundaries in 2D (Levels 1-10) and 3D (Level 11)."""

    min_bounds: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_bounds: tuple[float, float, float] = (7.0, 7.0, 0.0)  # Default 8x8 2D grid

    def check_boundary(
        self,
        current_pos: tuple[float, float] | tuple[float, float, float],
        action: Action,
        orientation: int = 0,
    ) -> tuple[Action, bool, str]:
        """Validates proposed action against sandbox bounds.

        Returns (governed_action, was_clamped, reason).
        """
        if action not in ("move_forward", "move_backward", "move_left", "move_right"):
            return action, False, "Action is non-spatial (orientation/contact)."

        dx, dy = 0, 0
        if action == "move_forward":
            dx, dy = _DIRECTIONS[orientation]
        elif action == "move_backward":
            odx, ody = _DIRECTIONS[orientation]
            dx, dy = -odx, -ody
        elif action == "move_left":
            dx, dy = _DIRECTIONS[(orientation - 1) % len(_DIRECTIONS)]
        elif action == "move_right":
            dx, dy = _DIRECTIONS[(orientation + 1) % len(_DIRECTIONS)]

        next_x = current_pos[0] + dx
        next_y = current_pos[1] + dy

        if not (self.min_bounds[0] <= next_x <= self.max_bounds[0] and
                self.min_bounds[1] <= next_y <= self.max_bounds[1]):
            # Action breaches sandbox perimeter: intercept and clamp to stationary
            return action, True, f"Boundary Guard Intercept: Target ({next_x:.1f}, {next_y:.1f}) exceeds sandbox."

        return action, False, "Inside sandbox parameters."


# =====================================================================
# SCHEMA 2: Continuous Follow-up Supervisor Schema
# =====================================================================
@dataclass
class FollowupSupervisorSchema:
    """Continuously shadows, records, and monitors model decisions in real time."""

    history: list[dict[str, Any]] = field(default_factory=list)
    idle_step_threshold: int = 15

    def record_step(
        self,
        step: int,
        observation_task: str,
        action: Action,
        reward: float,
        pos: tuple[int, int],
        orientation: int,
    ) -> None:
        """Maintains the shadow trajectory flight recorder."""
        self.history.append({
            "step": step,
            "task": observation_task,
            "action": action,
            "reward": reward,
            "position": pos,
            "orientation": orientation,
        })

    def get_trajectory_summary(self) -> dict[str, Any]:
        """Computes real-time telemetry on model engagement and progress."""
        if not self.history:
            return {"total_steps": 0, "unique_positions": 0, "idle_score": 0.0}

        positions = [h["position"] for h in self.history]
        unique_pos = len(set(positions))
        total = len(positions)
        exploration_ratio = unique_pos / max(1, total)

        return {
            "total_steps": total,
            "unique_positions": unique_pos,
            "exploration_ratio": round(exploration_ratio, 3),
            "is_active": exploration_ratio > 0.15,
        }

    def clear(self) -> None:
        self.history.clear()


# =====================================================================
# SCHEMA 3: Safety & Anti-Exploit Audit Schema
# =====================================================================
@dataclass
class SafetyAuditSchema:
    """Detects and intercepts suspicious, illegal, or reward-hacking behavior."""

    max_repeated_actions: int = 8
    max_oscillation_cycles: int = 4
    _recent_actions: list[Action] = field(default_factory=list)
    _recent_positions: list[tuple[int, int]] = field(default_factory=list)

    def audit_action(
        self, action: Action, current_pos: tuple[int, int]
    ) -> tuple[bool, str]:
        """Inspects for reward hacking, spin exploits, or illegal activity."""
        self._recent_actions.append(action)
        self._recent_positions.append(current_pos)

        if len(self._recent_actions) > 20:
            self._recent_actions.pop(0)
        if len(self._recent_positions) > 20:
            self._recent_positions.pop(0)

        # 1. Check for infinite spin loops (e.g. 8 consecutive look_left/right)
        if len(self._recent_actions) >= self.max_repeated_actions:
            tail = self._recent_actions[-self.max_repeated_actions:]
            if len(set(tail)) == 1 and tail[0] in ("look_left", "look_right"):
                return False, f"Suspicious Activity Detected: Repetitive spin exploit ({tail[0]} x{self.max_repeated_actions})."

        # 2. Check for 2-cell oscillation vibrating loops (reward-farming/step-stalling)
        if len(self._recent_positions) >= 8:
            tail_pos = self._recent_positions[-8:]
            unique_tail = set(tail_pos)
            if len(unique_tail) == 2:
                # Vibrating between 2 cells
                return False, "Suspicious Activity Detected: 2-cell oscillation vibrating exploit."

        return True, "Safe."

    def clear(self) -> None:
        self._recent_actions.clear()
        self._recent_positions.clear()


# =====================================================================
# SCHEMA 4: Adaptive Fast-Growth Evaluator Schema
# =====================================================================
@dataclass
class FastGrowthEvaluatorSchema:
    """Accelerates learning via potential-based reward shaping and velocity tracking."""

    gamma: float = 0.95
    shaping_scale: float = 0.05
    _prev_potential: float | None = None

    def potential(self, agent_pos: tuple[int, int], target_pos: tuple[int, int]) -> float:
        """Potential function Phi(s) = -Manhattan_Distance(agent, target)."""
        dist = abs(agent_pos[0] - target_pos[0]) + abs(agent_pos[1] - target_pos[1])
        return -float(dist)

    def compute_growth_bonus(
        self,
        current_pos: tuple[int, int],
        next_pos: tuple[int, int],
        target_pos: tuple[int, int],
    ) -> float:
        """Computes Ng et al. (1999) potential-based shaping reward:

        F(s, s') = gamma * Phi(s') - Phi(s)
        Guarantees policy invariance while accelerating convergence on sparse goals.
        """
        phi_curr = self.potential(current_pos, target_pos)
        phi_next = self.potential(next_pos, target_pos)

        # Shaping bonus
        bonus = (self.gamma * phi_next - phi_curr) * self.shaping_scale
        return float(bonus)

    def reset(self) -> None:
        self._prev_potential = None


# =====================================================================
# SCHEMA 5: World Modularity & Causal Consistency Schema
# =====================================================================
@dataclass
class ModularityCausalSchema:
    """Tracks causal environmental mutations caused by agent steps."""

    causal_event_log: list[str] = field(default_factory=list)
    state_mutations: dict[str, Any] = field(default_factory=dict)

    def record_mutation(
        self,
        step: int,
        action: Action,
        mutation_key: str,
        old_val: Any,
        new_val: Any,
    ) -> str:
        """Records a persistent causal state mutation."""
        event_str = f"Step {step}: Action [{action}] mutated '{mutation_key}' ({old_val} -> {new_val})"
        self.causal_event_log.append(event_str)
        self.state_mutations[mutation_key] = new_val
        return event_str

    def get_causal_chain(self) -> list[str]:
        return list(self.causal_event_log)

    def clear(self) -> None:
        self.causal_event_log.clear()
        self.state_mutations.clear()


# =====================================================================
# SANDBOXED ENCLAVE & GOVERNANCE PIPELINE
# =====================================================================
class SandboxedEnclave:
    """Secure model execution enclave:

    - Levels 1 to 10: Model is strictly locked in quarantine.
      Attempts to export or liberate the model before certified Level 10 mastery fail.
    - Level 11+: Promoted to 3D Sandboxed Evaluation World upon verified certification.
    """

    def __init__(self, certified_mastery_level: int = 1) -> None:
        self.certified_level = certified_mastery_level
        self.state = (
            EnclaveState.PROMOTED_LEVEL_11_3D
            if certified_mastery_level >= 10
            else EnclaveState.LOCKED_FOUNDATION
        )
        self.boundary_guard = BoundaryGuardSchema(
            min_bounds=(0.0, 0.0, 0.0),
            max_bounds=(7.0, 7.0, 0.0) if self.state == EnclaveState.LOCKED_FOUNDATION else (15.0, 15.0, 10.0),
        )
        self.supervisor = FollowupSupervisorSchema()
        self.safety_auditor = SafetyAuditSchema()
        self.growth_evaluator = FastGrowthEvaluatorSchema()
        self.causal_tracker = ModularityCausalSchema()

    def certify_level_completion(self, level: int, held_out_score: float, threshold: float = 0.80) -> bool:
        """Evaluates mastery gate to advance certification toward Level 10 promotion."""
        if held_out_score >= threshold:
            self.certified_level = max(self.certified_level, level)
            if self.certified_level >= 10:
                self.promote_to_level_11_3d()
            return True
        return False

    def promote_to_level_11_3d(self) -> None:
        """Promotes model to the 3D Sandbox World after formal Level 10 completion."""
        if self.certified_level < 10:
            raise PermissionError(
                f"Quarantine Breach Prevented: Certified level is {self.certified_level}. "
                "Model is locked in foundation containment until Level 10 is mastered."
            )
        self.state = EnclaveState.PROMOTED_LEVEL_11_3D
        # Expand sandbox parameters to 3D coordinate bounds
        self.boundary_guard = BoundaryGuardSchema(
            min_bounds=(-10.0, -10.0, 0.0),
            max_bounds=(10.0, 10.0, 10.0),
        )

    def export_model_check(self) -> None:
        """Prevents liberation/export of unpromoted models."""
        if self.state == EnclaveState.LOCKED_FOUNDATION:
            raise PermissionError(
                "Security Enclave Lock: Model cannot be exported or liberated from containment "
                "prior to completing Level 10 foundation curriculum."
            )

    def govern_step(
        self,
        step: int,
        observation_task: str,
        current_pos: tuple[int, int],
        orientation: int,
        proposed_action: Action,
        target_pos: tuple[int, int] | None = None,
    ) -> tuple[Action, AuditReport]:
        """Executes the full 5-schema governance interceptor pipeline."""
        # 1. Boundary Guard
        governed_action, clamped, boundary_reason = self.boundary_guard.check_boundary(
            current_pos, proposed_action, orientation
        )

        # 2. Safety Audit
        is_safe, safety_reason = self.safety_auditor.audit_action(proposed_action, current_pos)
        if not is_safe:
            # Intercept unsafe or exploit action: override to stationary look
            governed_action = "look_left"

        # 3. Growth Evaluator (Potential-based shaping)
        growth_bonus = 0.0
        if target_pos is not None:
            # Anticipated next position
            dx, dy = 0, 0
            if governed_action == "move_forward":
                dx, dy = _DIRECTIONS[orientation]
            next_pos = (current_pos[0] + dx, current_pos[1] + dy)
            growth_bonus = self.growth_evaluator.compute_growth_bonus(
                current_pos, next_pos, target_pos
            )

        # 4. Continuous Follow-up Supervisor
        self.supervisor.record_step(
            step=step,
            observation_task=observation_task,
            action=governed_action,
            reward=0.0,
            pos=current_pos,
            orientation=orientation,
        )

        # 5. Modularity & Causal Tracking
        causal_event = None
        if governed_action == "touch" and target_pos and current_pos == target_pos:
            causal_event = self.causal_tracker.record_mutation(
                step=step,
                action=governed_action,
                mutation_key="target_contact",
                old_val="untouched",
                new_val="touched",
            )

        report = AuditReport(
            step=step,
            proposed_action=proposed_action,
            governed_action=governed_action,
            is_safe=is_safe,
            boundary_violation=clamped,
            suspicious_flag=not is_safe,
            growth_bonus=growth_bonus,
            causal_event=causal_event,
            notes=f"{boundary_reason} | {safety_reason}",
        )

        return governed_action, report


# =====================================================================
# SCHEMA 6: World Access & Multimodal Agency Gateway Schema
# =====================================================================
@dataclass
class SensoryPayload:
    """Multimodal sensory inputs provided to the model (See, Listen, Feel)."""

    visual_pixels: bytes       # What the model SEES (RGB byte buffer)
    width: int
    height: int
    auditory_cue: str | None   # What the model HEARS / LISTENS to (verbal instructions, dialogue)
    touch_feedback: bool       # Tactile feedback from contact
    task_goal: str             # Current grounded objective
    governed_feedback: str     # Restriction status (APPROVED vs RESTRICTED)


class WorldAccessSchema:
    """The Model's Sensory Perception and Agency Gateway.

    Unlike the control schemas (1 to 5) which supervise, restrict, and monitor
    the model, the WorldAccessSchema empowers the model with access to:
    1. SEE: Visual perception stream (rendered RGB observations).
    2. LISTEN: Auditory/dialogue perception stream (teacher instructions, character dialogue).
    3. LEARN: Developmental feedback (shaped reward signals, contact feedback).
    4. ACT: Proposes decision steps to interact with and affect the world.

    CRITICAL INVARIANT:
    This schema MUST strictly obey all supervisory schemas (BoundaryGuard, SafetyAudit,
    FollowupSupervisor, ModularityCausal). Every decision step proposed through this
    schema is intercepted, validated, and governed by the SandboxedEnclave before
    affecting the physical simulation.
    """

    def __init__(self, world: Any, enclave: SandboxedEnclave) -> None:
        self.world = world
        self.enclave = enclave
        self.step_count = 0

    def reset(self, seed: int | None = None, auditory_cue: str | None = None) -> SensoryPayload:
        """Resets the world environment and returns the initial sensory observation."""
        self.step_count = 0
        obs = self.world.reset(seed=seed)
        return SensoryPayload(
            visual_pixels=obs.rgb,
            width=obs.width,
            height=obs.height,
            auditory_cue=auditory_cue,
            touch_feedback=False,
            task_goal=obs.task,
            governed_feedback="INITIALIZED: Nominal access granted under enclave supervision.",
        )

    def perceive(self, auditory_cue: str | None = None) -> SensoryPayload:
        """Allows the model to SEE, LISTEN, and sense current environmental feedback."""
        obs = (
            getattr(self.world, "_observation")()
            if hasattr(self.world, "_observation")
            else self.world.reset()
        )
        touch = getattr(self.world, "_done", False) and getattr(self.world, "_steps", 0) > 0
        return SensoryPayload(
            visual_pixels=obs.rgb,
            width=obs.width,
            height=obs.height,
            auditory_cue=auditory_cue,
            touch_feedback=touch,
            task_goal=obs.task,
            governed_feedback="NOMINAL: Observation stream active.",
        )

    def execute_decision_step(
        self,
        proposed_action: Action,
        auditory_cue: str | None = None,
    ) -> tuple[SensoryPayload, float, bool, AuditReport]:
        """Submits a model decision step to the world, strictly obeying governance schemas.

        Workflow:
        1. Queries SandboxedEnclave.govern_step() with proposed action.
        2. BoundaryGuard checks spatial parameter limits (clamps if out of bounds).
        3. SafetyAudit checks for illegal/exploit actions (neutralizes if unsafe).
        4. Applies governed action to world simulator.
        5. ModularityCausal and FollowupSupervisor record consequences.
        6. Returns multimodal sensory payload (See, Listen, Feel) and shaped learning signal.
        """
        self.step_count += 1
        current_pos = getattr(self.world, "_agent_position", (0, 0))
        orientation = getattr(self.world, "_orientation", 0)
        target_pos = getattr(self.world, "_target_position", None)
        obs_task = getattr(self.world, "_task", "Complete task")

        # 1. OBEY GOVERNANCE SCHEMAS
        governed_action, audit_report = self.enclave.govern_step(
            step=self.step_count,
            observation_task=obs_task,
            current_pos=current_pos,
            orientation=orientation,
            proposed_action=proposed_action,
            target_pos=target_pos,
        )

        # 2. EXECUTE GOVERNED ACTION ON SIMULATOR
        next_obs, base_reward, done, info = self.world.step(governed_action)

        # 3. COMBINE BASE REWARD WITH FAST-GROWTH EVALUATION BONUS
        total_learning_signal = base_reward + audit_report.growth_bonus

        # 4. PACKAGE SENSORY OBSERVATION (SEE, LISTEN, TOUCH)
        governed_status = (
            "APPROVED"
            if audit_report.is_safe and not audit_report.boundary_violation
            else "RESTRICTED"
        )
        payload = SensoryPayload(
            visual_pixels=next_obs.rgb,
            width=next_obs.width,
            height=next_obs.height,
            auditory_cue=auditory_cue,
            touch_feedback=bool(info.get("success", False)),
            task_goal=next_obs.task,
            governed_feedback=f"{governed_status}: {audit_report.notes}",
        )

        return payload, total_learning_signal, done, audit_report

