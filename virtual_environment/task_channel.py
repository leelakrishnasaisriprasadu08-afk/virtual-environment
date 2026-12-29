"""Typed boundary between curriculum-assigned tasks and learner responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from .world import Action


TaskPresentation = Literal["grounded", "text"]
ResponseKind = Literal["action", "text"]


@dataclass(frozen=True)
class TeacherTask:
    """A single current task, without curriculum or user-progress metadata."""

    instruction: str
    presentation: TaskPresentation
    response_kind: ResponseKind

    def __post_init__(self) -> None:
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("Task instruction must be a non-empty string.")
        if self.presentation not in ("grounded", "text"):
            raise ValueError("Task presentation must be 'grounded' or 'text'.")
        if self.response_kind not in ("action", "text"):
            raise ValueError("Response kind must be 'action' or 'text'.")
        if self.presentation == "grounded" and self.response_kind == "text":
            raise ValueError("A grounded task cannot require a text response.")

    def validate_response(self, response: LearnerResponse) -> None:
        """Reject replies that do not match this task's declared response channel."""
        if not isinstance(response, LearnerResponse):
            raise TypeError("Response must be a LearnerResponse.")
        if self.response_kind == "action" and response.action is None:
            raise ValueError("This task requires an action response.")
        if self.response_kind == "text" and response.text is None:
            raise ValueError("This task requires a text response.")


@dataclass(frozen=True)
class LearnerResponse:
    """One learner reply, represented as an action or generated text."""

    action: Action | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        if (self.action is None) == (self.text is None):
            raise ValueError("Provide exactly one of action or text.")
        if self.action is not None:
            if not isinstance(self.action, str) or self.action not in get_args(Action):
                raise ValueError(f"Unknown action response: {self.action}")
        if self.text is not None and (
            not isinstance(self.text, str) or not self.text.strip()
        ):
            raise ValueError("Text response must be a non-empty string.")
