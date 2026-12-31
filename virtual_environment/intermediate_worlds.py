"""Data-driven Social, Reasoning & Dialogue worlds for Levels 16-40.

One compact SocialDialogueWorld engine + 25 SocialWorldSpec configs keep the
entire intermediate tier (decision making, relationships, grounded language,
and multi-step planning) tiny, deterministic, and Ollama-ready via
SharedWeightNPCHub.
"""

from __future__ import annotations

from dataclasses import dataclass

from .foundation_worlds import (
    BaseGridWorld,
    _AMBER,
    _CYAN,
    _GREEN,
    _GRID,
    _PURPLE,
    _RED,
)
from .npc_world import CharacterProfile, DialogueProvider, ScriptedDialogueProvider, SharedWeightNPCHub


@dataclass(frozen=True)
class SocialWorldSpec:
    level: int
    name: str
    category: str
    npc_roles: tuple[str, ...]
    distractors: int = 1
    has_wall: bool = False
    requires_switch: bool = False
    requires_clue: bool = True
    clue_text: str = "Touch the green target."


class SocialDialogueWorld(BaseGridWorld):
    """Parameterized world for Levels 16-40 powered by SharedWeightNPCHub."""

    def __init__(
        self,
        spec: SocialWorldSpec,
        provider: DialogueProvider | None = None,
        model_name: str = "template-v1",
        max_steps: int = 80,
    ) -> None:
        self.spec = spec
        self.level = spec.level
        self.task_text = f"{spec.name}: talk with characters and complete the objective."
        self._custom_provider = provider
        self._model_name = model_name
        super().__init__(max_steps=max_steps)

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._stage_clue_done = not self.spec.requires_clue
        self._switch_on = not self.spec.requires_switch
        self._gate_pos: tuple[int, int] | None = None
        self._switch_pos: tuple[int, int] | None = None

        if self.spec.has_wall:
            door_y = self._random.randint(1, _GRID - 2)
            self._walls = {(4, y) for y in range(_GRID) if y != door_y}
            if self.spec.requires_switch:
                self._gate_pos = (4, door_y)
                self._walls.add(self._gate_pos)
            self._agent_position = (self._random.randint(0, 3), self._random.randrange(_GRID))
            occupied.add(self._agent_position)
            self._target_position = (self._random.randint(5, 7), self._random.randrange(_GRID))
            occupied.add(self._target_position)
        else:
            self._agent_position = self._free_cell(occupied)
            self._target_position = self._free_cell(occupied)

        if self.spec.requires_switch:
            self._switch_pos = self._free_cell(occupied)
            if self.spec.has_wall and self._switch_pos[0] >= 4:
                occupied.discard(self._switch_pos)
                self._switch_pos = (self._random.randint(0, 3), self._random.randrange(_GRID))
                while self._switch_pos in occupied or self._switch_pos in self._walls:
                    self._switch_pos = (self._random.randint(0, 3), self._random.randrange(_GRID))
                occupied.add(self._switch_pos)

        self._npc_positions: dict[str, tuple[int, int]] = {}
        responses: dict[str, list[str]] = {}
        for idx, role in enumerate(self.spec.npc_roles):
            npc_id = f"npc_{idx}"
            if self.spec.has_wall:
                pos = (self._random.randint(0, 3), self._random.randrange(_GRID))
                while pos in occupied or pos in self._walls:
                    pos = (self._random.randint(0, 3), self._random.randrange(_GRID))
                occupied.add(pos)
            else:
                pos = self._free_cell(occupied)
            self._npc_positions[npc_id] = pos
            responses[role.title()] = [self.spec.clue_text]

        provider = self._custom_provider or ScriptedDialogueProvider(responses=responses)
        self._hub = SharedWeightNPCHub(provider)
        for idx, role in enumerate(self.spec.npc_roles):
            self._hub.register(
                CharacterProfile(
                    character_id=f"npc_{idx}",
                    name=role.title(),
                    role=role,
                    persona=f"Act as a helpful {role} in {self.spec.category}.",
                    model_name=self._model_name,
                )
            )
        self._clue_npc_id = "npc_0" if self.spec.npc_roles else None

        self._distractor_positions: list[tuple[int, int]] = []
        for _ in range(self.spec.distractors):
            self._distractor_positions.append(self._free_cell(occupied))

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if self._clue_npc_id and faced == self._npc_positions.get(self._clue_npc_id):
            if not self._stage_clue_done:
                self._stage_clue_done = True
                turn = self._hub.speak(self._clue_npc_id, f"Help with {self.spec.name}.")
                self._task = f"{turn.speaker_name}: {turn.response}"
                return 0.25, False
            return 0.0, False

        if self._switch_pos is not None and faced == self._switch_pos and not self._switch_on:
            self._switch_on = True
            if self._gate_pos is not None:
                self._walls.discard(self._gate_pos)
            self._task = "Gate unlocked! Reach the target."
            return 0.25, False

        if faced == self._target_position:
            if self._stage_clue_done and self._switch_on:
                self._done = True
                return 1.0, True
            return -0.25, False

        if faced in self._distractor_positions:
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        for npc_id, pos in self._npc_positions.items():
            color = _GREEN if (npc_id == self._clue_npc_id and self._stage_clue_done) else _PURPLE
            self._draw_cell(pixels, pos, color, pad=3)
        if self._switch_pos is not None:
            self._draw_cell(pixels, self._switch_pos, _GREEN if self._switch_on else _AMBER, pad=4)
        for pos in self._distractor_positions:
            self._draw_cell(pixels, pos, _CYAN, pad=3)
        self._draw_cell(pixels, self._target_position, _GREEN if (self._stage_clue_done and self._switch_on) else _RED, pad=3)


INTERMEDIATE_WORLD_SPECS: dict[int, SocialWorldSpec] = {
    16: SocialWorldSpec(16, "Choice Under Rules", "Decision Making", ("mentor",), distractors=1, clue_text="Choose the verified goal."),
    17: SocialWorldSpec(17, "Risk vs Reward", "Decision Making", ("advisor",), distractors=2, clue_text="Avoid cyan traps; touch goal."),
    18: SocialWorldSpec(18, "Resource Tradeoff", "Decision Making", ("merchant",), distractors=1, has_wall=True, clue_text="Take the doorway to the goal."),
    19: SocialWorldSpec(19, "Delayed Choice", "Decision Making", ("guide",), distractors=2, requires_switch=True, clue_text="Flip switch before deciding."),
    20: SocialWorldSpec(20, "Multi-Option Triage", "Decision Making", ("coordinator", "observer"), distractors=2, clue_text="Confirm with coordinator first."),
    21: SocialWorldSpec(21, "Constraint Navigation", "Decision Making", ("warden",), has_wall=True, requires_switch=True, clue_text="Unlock gate via amber switch."),
    22: SocialWorldSpec(22, "Decision Capstone", "Decision Making", ("judge", "advisor"), distractors=2, has_wall=True, requires_switch=True, clue_text="Gate then goal."),
    23: SocialWorldSpec(23, "Greeting & Trust", "Social Relations", ("neighbor",), distractors=1, clue_text="Trust verified; proceed."),
    24: SocialWorldSpec(24, "Role Boundaries", "Social Relations", ("host", "guest"), distractors=1, clue_text="Ask host permission first."),
    25: SocialWorldSpec(25, "Turn-Taking", "Social Relations", ("speaker", "listener"), distractors=2, clue_text="Wait for turn, then act."),
    26: SocialWorldSpec(26, "Helping & Favors", "Social Relations", ("helper", "requester"), has_wall=True, clue_text="Cross doorway to assist."),
    27: SocialWorldSpec(27, "Group Consensus", "Social Relations", ("lead", "member"), distractors=2, requires_switch=True, clue_text="Activate shared switch."),
    28: SocialWorldSpec(28, "Social Capstone", "Social Relations", ("elder", "peer"), distractors=2, has_wall=True, requires_switch=True, clue_text="Respect rules, then reach goal."),
    29: SocialWorldSpec(29, "Vocabulary Grounding", "Language", ("tutor",), distractors=2, clue_text="Target is the final objective."),
    30: SocialWorldSpec(30, "Spatial Directions", "Language", ("navigator",), has_wall=True, clue_text="Pass through the room doorway."),
    31: SocialWorldSpec(31, "Clarification Q&A", "Language", ("teacher", "student"), distractors=2, clue_text="Confirmed target ready."),
    32: SocialWorldSpec(32, "Conditional Instructions", "Language", ("instructor",), requires_switch=True, clue_text="If locked, toggle switch."),
    33: SocialWorldSpec(33, "Multi-Speaker Context", "Language", ("analyst", "reporter"), distractors=2, has_wall=True, clue_text="Cross wall after briefing."),
    34: SocialWorldSpec(34, "Dialogue Capstone", "Language", ("linguist", "partner"), distractors=2, has_wall=True, requires_switch=True, clue_text="Brief, unlock, finish."),
    35: SocialWorldSpec(35, "Subgoal Decomposition", "Planning", ("planner",), requires_switch=True, clue_text="Step 1 switch, step 2 goal."),
    36: SocialWorldSpec(36, "Room-to-Room Plan", "Planning", ("architect",), has_wall=True, distractors=2, clue_text="Use doorway, skip cyan."),
    37: SocialWorldSpec(37, "Contingency Switch", "Planning", ("engineer",), has_wall=True, requires_switch=True, clue_text="Reset gate switch first."),
    38: SocialWorldSpec(38, "Team Handoff Plan", "Planning", ("captain", "scout"), distractors=2, has_wall=True, requires_switch=True, clue_text="Brief scout, open gate."),
    39: SocialWorldSpec(39, "Long-Horizon Task", "Planning", ("strategist", "aid"), distractors=3, has_wall=True, requires_switch=True, clue_text="Execute full sequence."),
    40: SocialWorldSpec(40, "Base-Model Graduation", "Planning", ("director", "mentor", "peer"), distractors=2, has_wall=True, requires_switch=True, clue_text="Graduated: finish final goal."),
}


def make_intermediate_world(
    level: int, provider: DialogueProvider | None = None
) -> SocialDialogueWorld:
    spec = INTERMEDIATE_WORLD_SPECS.get(level)
    if spec is None:
        raise ValueError(f"Level {level} is not in intermediate tier (16-40).")
    return SocialDialogueWorld(spec=spec, provider=provider)
