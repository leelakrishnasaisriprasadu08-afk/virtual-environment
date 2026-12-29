"""Curriculum controller managing staged progression across foundation levels.

Strictly preserves the research boundary: level names, curriculum numbers,
mastery thresholds, and roadmap metadata are exposed ONLY to the human user.
The autonomous learner receives strictly its current immediate sensory observation
and objective string.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

from .task_channel import ResponseKind, TaskPresentation, TeacherTask


@dataclass
class LevelSpec:
    level: int
    name: str
    description: str
    learner_objective: str
    mastery_threshold: float
    unlocked: bool = False
    mastered: bool = False
    best_score: float = 0.0


# Foundation curriculum levels (Levels 1–15) as specified in README.md & IMPLEMENTATION_PLAN.md
DEFAULT_CURRICULUM_SPECS = (
    LevelSpec(
        level=1,
        name="Sensing and Action",
        description="Perceive rendered visual environment and execute look, move, and touch actions.",
        learner_objective="Touch the highlighted target.",
        mastery_threshold=0.20,
        unlocked=True,
    ),
    LevelSpec(
        level=2,
        name="Visual Symbols",
        description="Distinguish and identify rendered symbols and letters from pixel observations.",
        learner_objective="Locate and touch the requested visual symbol.",
        mastery_threshold=0.30,
        unlocked=False,
    ),
    LevelSpec(
        level=3,
        name="Word Formation",
        description="Combine visual symbols in sequence to satisfy a displayed objective.",
        learner_objective="Touch symbols in the specified sequence.",
        mastery_threshold=0.35,
        unlocked=False,
    ),
    LevelSpec(
        level=4,
        name="Basic Logic",
        description="Solve observable rule-based and cause-and-effect reasoning tasks.",
        learner_objective="Follow the environmental rule to reach the goal.",
        mastery_threshold=0.40,
        unlocked=False,
    ),
    LevelSpec(
        level=5,
        name="Scripted Communication",
        description="Interact with authored characters to coordinate and achieve shared goals.",
        learner_objective="Coordinate with characters using communicative acts.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=6,
        name="Object Properties & Affordances",
        description="Discriminate object attributes: color, size, shape, and state.",
        learner_objective="Interact with objects matching the target attribute.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=7,
        name="Spatial Relations & Navigation",
        description="Navigate multi-room layouts and spatial constraints.",
        learner_objective="Navigate to designated rooms and positions.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=8,
        name="Cause and Effect Dynamics",
        description="Operate levers, switches, and environmental state changers.",
        learner_objective="Trigger environmental changes to unlock targets.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=9,
        name="Temporal Memory & Sequences",
        description="Retain observations across time steps to solve delayed-match tasks.",
        learner_objective="Recall prior cues to make the correct choice.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=10,
        name="Sequential Planning",
        description="Formulate and execute multi-stage dependency plans.",
        learner_objective="Complete prerequisites in order before final goal.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=11,
        name="Problem Solving under Uncertainty",
        description="Gather missing information to disambiguate ambiguous states.",
        learner_objective="Explore to identify hidden goals.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=12,
        name="Social Roleplaying & Etiquette",
        description="Follow role expectations and social rules with simulated agents.",
        learner_objective="Participate appropriately in roleplay interactions.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=13,
        name="Cooperative Problem Solving",
        description="Collaborate with a partner agent to open doors or move heavy items.",
        learner_objective="Synchronize actions with partner agent.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=14,
        name="Cross-Task Transfer",
        description="Apply learned skills to novel combinations without new training.",
        learner_objective="Solve unfamiliar task combinations.",
        mastery_threshold=0.50,
        unlocked=False,
    ),
    LevelSpec(
        level=15,
        name="Foundation Capstone",
        description="Integrated persistent multi-task challenge testing all foundation skills.",
        learner_objective="Successfully complete composite foundation scenario.",
        mastery_threshold=0.60,
        unlocked=False,
    ),
)


class CurriculumController:
    """Manages curriculum gates and human-facing progress dashboard."""

    def __init__(self, state_file: str | Path = "checkpoints/curriculum_state.json") -> None:
        self.state_file = Path(state_file).expanduser()
        self.levels: list[LevelSpec] = [LevelSpec(**asdict(spec)) for spec in DEFAULT_CURRICULUM_SPECS]
        self.load_state()

    def get_current_level(self) -> LevelSpec:
        """Returns the highest currently unlocked, non-mastered level."""
        for level in self.levels:
            if level.unlocked and not level.mastered:
                return level
        return self.levels[-1]

    def get_learner_objective(self) -> str:
        """Returns only the current task text, never user-facing curriculum metadata."""
        return self.get_current_level().learner_objective

    def get_teacher_task(
        self,
        presentation: TaskPresentation = "grounded",
        response_kind: ResponseKind = "action",
    ) -> TeacherTask:
        """Builds the current task message; text channels require Level 3 mastery."""
        if (presentation == "text" or response_kind == "text") and not self.levels[2].mastered:
            raise ValueError("Text task channels require demonstrated Level 3 mastery.")
        return TeacherTask(
            instruction=self.get_learner_objective(),
            presentation=presentation,
            response_kind=response_kind,
        )

    def record_evaluation(self, level_num: int, score: float) -> tuple[bool, str]:
        """Evaluates whether the agent passes the held-out mastery gate to unlock next level."""
        target = next((lvl for lvl in self.levels if lvl.level == level_num), None)
        if target is None:
            raise ValueError(f"Unknown level: {level_num}")
        if not target.unlocked:
            raise ValueError(f"Level {level_num} is locked and cannot be evaluated.")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            raise ValueError("Evaluation score must be a finite value between 0 and 1.")

        target.best_score = max(target.best_score, score)
        if score >= target.mastery_threshold:
            target.mastered = True
            # Unlock next level
            next_lvl = next((lvl for lvl in self.levels if lvl.level == level_num + 1), None)
            if next_lvl:
                next_lvl.unlocked = True
                msg = (
                    f"Mastery Gate Passed! Score: {score:.1%} (Threshold: {target.mastery_threshold:.1%}). "
                    f"Unlocked Level {next_lvl.level}: {next_lvl.name}!"
                )
            else:
                msg = f"All 15 Foundation Levels Mastered! Final score: {score:.1%}."
            self.save_state()
            return True, msg

        self.save_state()
        return False, (
            f"Mastery Gate Not Met. Score: {score:.1%} (Required: {target.mastery_threshold:.1%}). "
            f"Continue training Level {target.level}."
        )

    def render_user_dashboard(self) -> str:
        """Renders a user-only progress dashboard for terminal or thesis display."""
        lines = [
            "==========================================================================",
            "            VIRTUAL AI LEARNING ENVIRONMENT: CURRICULUM DASHBOARD         ",
            "==========================================================================",
            f"{'Lvl':<4} {'Level Name':<32} {'Status':<12} {'Mastery Gate':<14} {'Best Score'}",
            "--------------------------------------------------------------------------",
        ]
        for lvl in self.levels:
            if lvl.mastered:
                status = "[MASTERED]"
            elif lvl.unlocked:
                status = ">> ACTIVE"
            else:
                status = "   LOCKED"
            score_str = f"{lvl.best_score:.1%}" if lvl.best_score > 0 else "--"
            lines.append(
                f"{lvl.level:<4} {lvl.name:<32} {status:<12} {lvl.mastery_threshold:>12.0%}   {score_str:>10}"
            )
        lines.append("==========================================================================")
        return "\n".join(lines)

    def save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(lvl) for lvl in self.levels]
        self.state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_state(self) -> None:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.levels = [LevelSpec(**item) for item in data]
            except Exception:
                pass
