"""Versioned, task-only goal inputs for goal-conditioned policies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


GOAL_SCHEMA_VERSION = "1.0"
class GoalID(str, Enum):
    HIGHLIGHTED_TARGET = "highlighted_target"
    SYMBOL_A = "symbol_a"
    SYMBOL_B = "symbol_b"


GOAL_IDS = tuple(goal.value for goal in GoalID)


@dataclass(frozen=True)
class GoalSpec:
    """Describes only the current objective, never the curriculum stage."""

    goal_id: GoalID

    def __post_init__(self) -> None:
        if not isinstance(self.goal_id, GoalID):
            raise ValueError(f"Unknown goal ID: {self.goal_id}")

    def to_vector(self) -> tuple[float, ...]:
        """Return the stable one-hot representation for goal schema v1."""
        return tuple(float(goal == self.goal_id.value) for goal in GOAL_IDS)


GOAL_VECTOR_SIZE = len(GOAL_IDS)
