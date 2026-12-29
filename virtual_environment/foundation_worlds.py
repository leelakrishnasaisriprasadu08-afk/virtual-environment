"""Compact, shared-engine grid worlds for Foundation Curriculum Levels 4-10.

Uses a single lightweight BaseGridWorld renderer (128x128x3 RGB, 8x8 grid,
4x4 yellow orientation eye) so every level stays small, deterministic,
and strictly hides privileged coordinates/metadata from PixelObservation.
"""

from __future__ import annotations

import random
from typing import Any

from .npc_world import CharacterProfile, ScriptedDialogueProvider, SharedWeightNPCHub
from .world import Action, PixelObservation, _ACTIONS, _DIRECTIONS


_GRID = 8
_CELL = 16
_IMG = _GRID * _CELL
_MAX_STEPS = 64

_FLOOR = (224, 228, 220)
_GRID_LINE = (160, 166, 157)
_AGENT = (45, 92, 210)
_EYE = (255, 230, 64)
_WALL = (75, 85, 99)
_RED = (220, 48, 48)
_GREEN = (34, 177, 76)
_PURPLE = (147, 51, 234)
_AMBER = (245, 158, 11)
_CYAN = (6, 182, 212)


class BaseGridWorld:
    """Shared deterministic 8x8 pixel-world base for Levels 4-10."""

    level: int = 0
    task_text: str = "Complete the task."

    def __init__(self, max_steps: int = _MAX_STEPS) -> None:
        self._max_steps = max_steps
        self._random = random.Random()
        self._agent_position = (0, 0)
        self._orientation = 0
        self._steps = 0
        self._done = False
        self._walls: set[tuple[int, int]] = set()
        self._target_position: tuple[int, int] = (0, 0)
        self._task = self.task_text

    def _free_cell(self, occupied: set[tuple[int, int]]) -> tuple[int, int]:
        while True:
            pos = (self._random.randrange(_GRID), self._random.randrange(_GRID))
            if pos not in occupied and pos not in self._walls:
                occupied.add(pos)
                return pos

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        raise NotImplementedError

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        raise NotImplementedError

    def _render_objects(self, pixels: bytearray) -> None:
        raise NotImplementedError

    def reset(self, seed: int | None = None) -> PixelObservation:
        self._random = random.Random(seed)
        self._walls = set()
        self._steps = 0
        self._done = False
        self._task = self.task_text
        self._orientation = self._random.randrange(len(_DIRECTIONS))
        occupied: set[tuple[int, int]] = set()
        self._setup_level(occupied)
        if not occupied or self._agent_position not in occupied:
            self._agent_position = self._free_cell(occupied)
        return self._observation()

    def step(self, action: Action) -> tuple[PixelObservation, float, bool, dict[str, Any]]:
        if not isinstance(action, str) or action not in _ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self._done:
            raise RuntimeError("Episode is complete; call reset() before stepping again.")

        self._steps += 1
        reward = 0.0
        success = False

        if action == "look_left":
            self._orientation = (self._orientation - 1) % 4
        elif action == "look_right":
            self._orientation = (self._orientation + 1) % 4
        elif action == "touch":
            dx, dy = _DIRECTIONS[self._orientation]
            faced = (self._agent_position[0] + dx, self._agent_position[1] + dy)
            reward, success = self._on_touch(faced)
        else:
            dx, dy = self._move_delta(action)
            nx, ny = self._agent_position[0] + dx, self._agent_position[1] + dy
            if 0 <= nx < _GRID and 0 <= ny < _GRID and (nx, ny) not in self._walls:
                self._agent_position = (nx, ny)

        if self._steps >= self._max_steps:
            self._done = True

        return self._observation(), reward, self._done, {"success": success}

    def _move_delta(self, action: Action) -> tuple[int, int]:
        if action == "move_forward":
            return _DIRECTIONS[self._orientation]
        if action == "move_backward":
            dx, dy = _DIRECTIONS[self._orientation]
            return -dx, -dy
        if action == "move_left":
            return _DIRECTIONS[(self._orientation - 1) % 4]
        return _DIRECTIONS[(self._orientation + 1) % 4]

    def _fill(self, pixels: bytearray, x: int, y: int, w: int, h: int, color: tuple[int, int, int]) -> None:
        row = bytes(color) * w
        for r in range(y, y + h):
            off = (r * _IMG + x) * 3
            pixels[off : off + len(row)] = row

    def _draw_cell(self, pixels: bytearray, pos: tuple[int, int], color: tuple[int, int, int], pad: int = 3) -> None:
        self._fill(pixels, pos[0] * _CELL + pad, pos[1] * _CELL + pad, _CELL - pad * 2, _CELL - pad * 2, color)

    def _draw_diamond(self, pixels: bytearray, pos: tuple[int, int], color: tuple[int, int, int]) -> None:
        cx, cy = pos[0] * _CELL + 8, pos[1] * _CELL + 8
        for dy in range(-5, 6):
            span = 5 - abs(dy)
            self._fill(pixels, cx - span, cy + dy, span * 2 + 1, 1, color)

    def _observation(self) -> PixelObservation:
        pixels = bytearray(_FLOOR * (_IMG * _IMG))
        for i in range(_GRID + 1):
            c = min(i * _CELL, _IMG - 1)
            self._fill(pixels, 0, c, _IMG, 1, _GRID_LINE)
            self._fill(pixels, c, 0, 1, _IMG, _GRID_LINE)

        for wall in self._walls:
            self._draw_cell(pixels, wall, _WALL, pad=1)

        self._render_objects(pixels)

        ax, ay = self._agent_position
        self._draw_cell(pixels, (ax, ay), _AGENT, pad=4)
        dx, dy = _DIRECTIONS[self._orientation]
        self._fill(pixels, ax * _CELL + 6 + dx * 2, ay * _CELL + 6 + dy * 2, 4, 4, _EYE)

        return PixelObservation(width=_IMG, height=_IMG, rgb=bytes(pixels), task=self._task, goal=None)


class BasicLogicWorld(BaseGridWorld):
    """Level 4: Green rule tile -> touch left option; purple -> touch right option."""

    level = 4
    task_text = "Follow the colored rule tile to touch the matching target."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._agent_position = self._free_cell(occupied)
        self._rule_pos = self._free_cell(occupied)
        self._opt_a = self._free_cell(occupied)
        self._opt_b = self._free_cell(occupied)
        self._rule_is_a = self._random.choice((True, False))
        self._target_position = self._opt_a if self._rule_is_a else self._opt_b
        self._distractor = self._opt_b if self._rule_is_a else self._opt_a

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._target_position:
            self._done = True
            return 1.0, True
        if faced == self._distractor:
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._rule_pos, _GREEN if self._rule_is_a else _PURPLE, pad=4)
        self._draw_cell(pixels, self._opt_a, _GREEN, pad=3)
        self._draw_cell(pixels, self._opt_b, _PURPLE, pad=3)


class ScriptedCommunicationWorld(BaseGridWorld):
    """Level 5: Touch the NPC for a scripted clue naming the correct target color."""

    level = 5
    task_text = "Ask the guide, then touch the correct target."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._agent_position = self._free_cell(occupied)
        self._npc_pos = self._free_cell(occupied)
        self._opt_red = self._free_cell(occupied)
        self._opt_cyan = self._free_cell(occupied)
        self._want_red = self._random.choice((True, False))
        self._target_position = self._opt_red if self._want_red else self._opt_cyan
        self._distractor = self._opt_cyan if self._want_red else self._opt_red
        self._asked = False
        clue_color = "red" if self._want_red else "cyan"
        self._hub = SharedWeightNPCHub(
            ScriptedDialogueProvider(responses={"Guide": [f"Touch the {clue_color} target."]})
        )
        self._hub.register(
            CharacterProfile("guide", "Guide", "helper", "Give short clues.", "template-v1")
        )

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._npc_pos and not self._asked:
            self._asked = True
            turn = self._hub.speak("guide", "Which target should I touch?")
            self._task = f"Guide: {turn.response}"
            return 0.2, False
        if faced == self._target_position:
            self._done = True
            return 1.0, True
        if faced == self._distractor:
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._npc_pos, _AMBER, pad=3)
        self._draw_cell(pixels, self._opt_red, _RED, pad=3)
        self._draw_cell(pixels, self._opt_cyan, _CYAN, pad=3)


class ObjectPropertiesWorld(BaseGridWorld):
    """Level 6: Distinguish objects by color and shape (square vs. diamond)."""

    level = 6
    task_text = "Touch the object matching the requested shape and color."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._agent_position = self._free_cell(occupied)
        specs = [("red", "square"), ("red", "diamond"), ("green", "square"), ("green", "diamond")]
        self._objects = {spec: self._free_cell(occupied) for spec in specs}
        self._target_spec = self._random.choice(specs)
        self._target_position = self._objects[self._target_spec]
        self._task = f"Touch the {self._target_spec[0]} {self._target_spec[1]}."

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._target_position:
            self._done = True
            return 1.0, True
        if faced in self._objects.values():
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        for (color_name, shape), pos in self._objects.items():
            color = _RED if color_name == "red" else _GREEN
            if shape == "square":
                self._draw_cell(pixels, pos, color, pad=3)
            else:
                self._draw_diamond(pixels, pos, color)


class SpatialNavigationWorld(BaseGridWorld):
    """Level 7: Navigate through a doorway wall separating two rooms."""

    level = 7
    task_text = "Navigate through the doorway and touch the target."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        wall_x = 4
        door_y = self._random.randint(1, _GRID - 2)
        self._walls = {(wall_x, y) for y in range(_GRID) if y != door_y}
        self._agent_position = (self._random.randint(0, wall_x - 1), self._random.randrange(_GRID))
        occupied.add(self._agent_position)
        self._target_position = (self._random.randint(wall_x + 1, _GRID - 1), self._random.randrange(_GRID))
        occupied.add(self._target_position)

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._target_position:
            self._done = True
            return 1.0, True
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._target_position, _RED, pad=3)


class CauseEffectWorld(BaseGridWorld):
    """Level 8: Touch the amber switch to unlock the gate and reach the target."""

    level = 8
    task_text = "Activate the switch to open the gate, then touch the target."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._switch_on = False
        self._gate_pos = (4, 3)
        self._walls = {(4, y) for y in range(_GRID) if y != 3} | {self._gate_pos}
        self._agent_position = (1, 3)
        self._switch_pos = (2, 1)
        self._target_position = (6, 3)
        occupied.update({self._agent_position, self._switch_pos, self._target_position})

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._switch_pos and not self._switch_on:
            self._switch_on = True
            self._walls.discard(self._gate_pos)
            self._task = "Gate open! Touch the target."
            return 0.3, False
        if faced == self._target_position and self._switch_on:
            self._done = True
            return 1.0, True
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._switch_pos, _GREEN if self._switch_on else _AMBER, pad=4)
        self._draw_cell(pixels, self._target_position, _RED, pad=3)


class TemporalMemoryWorld(BaseGridWorld):
    """Level 9: Cue flashes for 3 steps, then disappears; touch the remembered target."""

    level = 9
    task_text = "Remember the cue color, then touch the matching target."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._agent_position = self._free_cell(occupied)
        self._cue_pos = self._free_cell(occupied)
        self._opt_red = self._free_cell(occupied)
        self._opt_cyan = self._free_cell(occupied)
        self._want_red = self._random.choice((True, False))
        self._target_position = self._opt_red if self._want_red else self._opt_cyan
        self._distractor = self._opt_cyan if self._want_red else self._opt_red

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._target_position:
            self._done = True
            return 1.0, True
        if faced == self._distractor:
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        if self._steps < 3:
            self._draw_cell(pixels, self._cue_pos, _RED if self._want_red else _CYAN, pad=4)
        self._draw_cell(pixels, self._opt_red, _RED, pad=3)
        self._draw_cell(pixels, self._opt_cyan, _CYAN, pad=3)


class SequentialPlanningWorld(BaseGridWorld):
    """Level 10: Complete ordered plan — Key -> Switch -> Goal."""

    level = 10
    task_text = "Complete the plan in order: key, then switch, then goal."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._stage = 0
        self._agent_position = self._free_cell(occupied)
        self._key_pos = self._free_cell(occupied)
        self._switch_pos = self._free_cell(occupied)
        self._target_position = self._free_cell(occupied)

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if self._stage == 0 and faced == self._key_pos:
            self._stage = 1
            self._task = "Key collected! Now activate the switch."
            return 0.2, False
        if self._stage == 1 and faced == self._switch_pos:
            self._stage = 2
            self._task = "Switch active! Now touch the goal."
            return 0.3, False
        if self._stage == 2 and faced == self._target_position:
            self._done = True
            return 1.0, True
        if faced in (self._key_pos, self._switch_pos, self._target_position):
            return -0.2, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        if self._stage < 1:
            self._draw_diamond(pixels, self._key_pos, _AMBER)
        if self._stage < 2:
            self._draw_cell(pixels, self._switch_pos, _CYAN, pad=4)
        self._draw_cell(pixels, self._target_position, _GREEN if self._stage == 2 else _RED, pad=3)


class UncertaintyWorld(BaseGridWorld):
    """Level 11: Two identical boxes hide the goal; ask the scout to disambiguate."""

    level = 11
    task_text = "Explore to identify which box holds the goal."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._agent_position = self._free_cell(occupied)
        self._scout_pos = self._free_cell(occupied)
        self._box_a = self._free_cell(occupied)
        self._box_b = self._free_cell(occupied)
        self._is_a = self._random.choice((True, False))
        self._target_position = self._box_a if self._is_a else self._box_b
        self._distractor = self._box_b if self._is_a else self._box_a
        self._revealed = False

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._scout_pos and not self._revealed:
            self._revealed = True
            self._task = "Target box revealed! Touch the green box."
            return 0.2, False
        if faced == self._target_position:
            self._done = True
            return 1.0, True
        if faced == self._distractor:
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._scout_pos, _CYAN, pad=4)
        self._draw_cell(pixels, self._target_position, _GREEN if self._revealed else _AMBER, pad=3)
        self._draw_cell(pixels, self._distractor, _AMBER, pad=3)


class SocialRoleplayWorld(BaseGridWorld):
    """Level 12: Greet the host NPC first (etiquette) before taking the target item."""

    level = 12
    task_text = "Greet the host first, then touch the target item."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._agent_position = self._free_cell(occupied)
        self._host_pos = self._free_cell(occupied)
        self._target_position = self._free_cell(occupied)
        self._greeted = False
        self._hub = SharedWeightNPCHub(
            ScriptedDialogueProvider(responses={"Host": ["Welcome! You may take the item now."]})
        )
        self._hub.register(
            CharacterProfile("host", "Host", "greeter", "Enforce polite greeting.", "template-v1")
        )

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._host_pos and not self._greeted:
            self._greeted = True
            turn = self._hub.speak("host", "Hello!")
            self._task = f"Host: {turn.response}"
            return 0.25, False
        if faced == self._target_position:
            if self._greeted:
                self._done = True
                return 1.0, True
            return -0.3, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._host_pos, _GREEN if self._greeted else _PURPLE, pad=3)
        self._draw_cell(pixels, self._target_position, _RED, pad=3)


class CooperativeWorld(BaseGridWorld):
    """Level 13: Coordinate with a partner NPC to unlock the shared gate."""

    level = 13
    task_text = "Signal the partner and activate your switch to reach the goal."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._gate_pos = (4, 3)
        self._walls = {(4, y) for y in range(_GRID) if y != 3} | {self._gate_pos}
        self._agent_position = (1, 3)
        self._partner_pos = (2, 1)
        self._switch_pos = (2, 5)
        self._target_position = (6, 3)
        self._partner_ready = False
        self._agent_switch = False
        occupied.update({self._agent_position, self._partner_pos, self._switch_pos, self._target_position})

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._partner_pos and not self._partner_ready:
            self._partner_ready = True
            if self._agent_switch:
                self._walls.discard(self._gate_pos)
            self._task = "Partner ready!"
            return 0.2, False
        if faced == self._switch_pos and not self._agent_switch:
            self._agent_switch = True
            if self._partner_ready:
                self._walls.discard(self._gate_pos)
            self._task = "Switch pressed!"
            return 0.2, False
        if faced == self._target_position and self._partner_ready and self._agent_switch:
            self._done = True
            return 1.0, True
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._partner_pos, _GREEN if self._partner_ready else _CYAN, pad=3)
        self._draw_cell(pixels, self._switch_pos, _GREEN if self._agent_switch else _AMBER, pad=4)
        self._draw_cell(pixels, self._target_position, _RED, pad=3)


class CrossTaskTransferWorld(BaseGridWorld):
    """Level 14: Novel combo — doorway wall + switch gate + shape distractor."""

    level = 14
    task_text = "Open the gate and touch the green diamond target."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._gate_pos = (4, 2)
        self._walls = {(4, y) for y in range(_GRID) if y != 2} | {self._gate_pos}
        self._agent_position = (1, 5)
        self._switch_pos = (2, 2)
        self._target_position = (6, 2)
        self._distractor = (6, 5)
        self._switch_on = False
        occupied.update({self._agent_position, self._switch_pos, self._target_position, self._distractor})

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if faced == self._switch_pos and not self._switch_on:
            self._switch_on = True
            self._walls.discard(self._gate_pos)
            self._task = "Gate open! Touch the green diamond."
            return 0.25, False
        if faced == self._target_position and self._switch_on:
            self._done = True
            return 1.0, True
        if faced == self._distractor:
            self._done = True
            return -0.5, False
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._switch_pos, _GREEN if self._switch_on else _AMBER, pad=4)
        self._draw_diamond(pixels, self._target_position, _GREEN)
        self._draw_cell(pixels, self._distractor, _RED, pad=3)


class FoundationCapstoneWorld(BaseGridWorld):
    """Level 15: Integrated capstone — NPC greeting -> key -> switch/gate -> goal."""

    level = 15
    task_text = "Capstone: greet guide, collect key, open gate, and touch goal."

    def _setup_level(self, occupied: set[tuple[int, int]]) -> None:
        self._gate_pos = (4, 4)
        self._walls = {(4, y) for y in range(_GRID) if y != 4} | {self._gate_pos}
        self._agent_position = (1, 1)
        self._guide_pos = (2, 1)
        self._key_pos = (1, 4)
        self._switch_pos = (2, 6)
        self._target_position = (6, 4)
        self._stage = 0
        occupied.update({self._agent_position, self._guide_pos, self._key_pos, self._switch_pos, self._target_position})

    def _on_touch(self, faced: tuple[int, int]) -> tuple[float, bool]:
        if self._stage == 0 and faced == self._guide_pos:
            self._stage = 1
            self._task = "Stage 1 done! Collect the amber diamond key."
            return 0.2, False
        if self._stage == 1 and faced == self._key_pos:
            self._stage = 2
            self._task = "Key collected! Activate the cyan switch."
            return 0.2, False
        if self._stage == 2 and faced == self._switch_pos:
            self._stage = 3
            self._walls.discard(self._gate_pos)
            self._task = "Gate open! Touch the green capstone goal."
            return 0.3, False
        if self._stage == 3 and faced == self._target_position:
            self._done = True
            return 1.0, True
        return 0.0, False

    def _render_objects(self, pixels: bytearray) -> None:
        self._draw_cell(pixels, self._guide_pos, _GREEN if self._stage >= 1 else _PURPLE, pad=3)
        if self._stage < 2:
            self._draw_diamond(pixels, self._key_pos, _AMBER)
        if self._stage < 3:
            self._draw_cell(pixels, self._switch_pos, _CYAN, pad=4)
        self._draw_cell(pixels, self._target_position, _GREEN if self._stage == 3 else _RED, pad=3)


FOUNDATION_WORLD_CLASSES: dict[int, type[BaseGridWorld]] = {
    4: BasicLogicWorld,
    5: ScriptedCommunicationWorld,
    6: ObjectPropertiesWorld,
    7: SpatialNavigationWorld,
    8: CauseEffectWorld,
    9: TemporalMemoryWorld,
    10: SequentialPlanningWorld,
    11: UncertaintyWorld,
    12: SocialRoleplayWorld,
    13: CooperativeWorld,
    14: CrossTaskTransferWorld,
    15: FoundationCapstoneWorld,
}
