"""Level 2 Environment: Visual Symbol Identification in a rendered pixel world.

The environment renders the agent and multiple distinct visual symbols (e.g., 'A' and 'B')
as pixel glyphs on an 8x8 grid. The agent must visually distinguish the requested symbol
from distractors and touch it.
"""

from __future__ import annotations

import random
from typing import Literal

from .goals import GoalID, GoalSpec
from .world import Action, PixelObservation, _ACTIONS, _DIRECTIONS


SymbolType = Literal["A", "B"]
_SYMBOLS: tuple[SymbolType, ...] = ("A", "B")

_GRID_SIZE = 8
_CELL_SIZE = 16
_IMAGE_SIZE = _GRID_SIZE * _CELL_SIZE
_MAX_STEPS = 64
_SYMBOL_COLOR = (220, 48, 48)

# Simple 5x7 pixel bitmap fonts for symbols 'A' and 'B'
# 1 = symbol foreground, 0 = background
_GLYPHS: dict[SymbolType, tuple[tuple[int, ...], ...]] = {
    "A": (
        (0, 1, 1, 1, 0),
        (1, 0, 0, 0, 1),
        (1, 0, 0, 0, 1),
        (1, 1, 1, 1, 1),
        (1, 0, 0, 0, 1),
        (1, 0, 0, 0, 1),
        (1, 0, 0, 0, 1),
    ),
    "B": (
        (1, 1, 1, 1, 0),
        (1, 0, 0, 0, 1),
        (1, 1, 1, 1, 0),
        (1, 0, 0, 0, 1),
        (1, 0, 0, 0, 1),
        (1, 1, 1, 1, 0),
        (0, 0, 0, 0, 0),
    ),
}


class SymbolWorld:
    """Level 2: Learn to visually distinguish and touch the requested visual symbol."""

    def __init__(self) -> None:
        self._random = random.Random()
        self._agent_position = (0, 0)
        self._symbol_positions: dict[SymbolType, tuple[int, int]] = {}
        self._target_symbol: SymbolType = "A"
        self._orientation = 0
        self._steps = 0
        self._done = False

    def reset(self, seed: int | None = None) -> PixelObservation:
        self._random = random.Random(seed)
        self._agent_position = (
            self._random.randrange(_GRID_SIZE),
            self._random.randrange(_GRID_SIZE),
        )

        occupied = {self._agent_position}
        self._symbol_positions = {}
        for sym in _SYMBOLS:
            while True:
                pos = (
                    self._random.randrange(_GRID_SIZE),
                    self._random.randrange(_GRID_SIZE),
                )
                if pos not in occupied:
                    occupied.add(pos)
                    self._symbol_positions[sym] = pos
                    break

        self._target_symbol = self._random.choice(_SYMBOLS)
        self._orientation = self._random.randrange(len(_DIRECTIONS))
        self._steps = 0
        self._done = False
        return self._observation()

    def step(self, action: Action) -> tuple[PixelObservation, float, bool, dict[str, bool]]:
        if action not in _ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self._done:
            raise RuntimeError("Episode is complete; call reset() before stepping again.")

        self._steps += 1
        reward = 0.0

        if action == "look_left":
            self._orientation = (self._orientation - 1) % len(_DIRECTIONS)
        elif action == "look_right":
            self._orientation = (self._orientation + 1) % len(_DIRECTIONS)
        elif action == "touch":
            dx, dy = _DIRECTIONS[self._orientation]
            faced_cell = (self._agent_position[0] + dx, self._agent_position[1] + dy)
            target_pos = self._symbol_positions.get(self._target_symbol)
            distractor_symbol = "B" if self._target_symbol == "A" else "A"
            distractor_pos = self._symbol_positions.get(distractor_symbol)

            if faced_cell == target_pos:
                reward = 1.0
                self._done = True
            elif faced_cell == distractor_pos:
                reward = -0.5
                self._done = True
        else:
            dx, dy = self._movement_delta(action)
            next_position = (self._agent_position[0] + dx, self._agent_position[1] + dy)
            if 0 <= next_position[0] < _GRID_SIZE and 0 <= next_position[1] < _GRID_SIZE:
                self._agent_position = next_position

        if self._steps >= _MAX_STEPS:
            self._done = True

        info = {"success": reward > 0}
        return self._observation(), reward, self._done, info

    def _movement_delta(self, action: Action) -> tuple[int, int]:
        if action == "move_forward":
            return _DIRECTIONS[self._orientation]
        if action == "move_backward":
            dx, dy = _DIRECTIONS[self._orientation]
            return -dx, -dy
        if action == "move_left":
            return _DIRECTIONS[(self._orientation - 1) % len(_DIRECTIONS)]
        if action == "move_right":
            return _DIRECTIONS[(self._orientation + 1) % len(_DIRECTIONS)]
        raise ValueError(f"Action is not a movement action: {action}")

    def _observation(self) -> PixelObservation:
        pixels = bytearray([224, 228, 220] * (_IMAGE_SIZE * _IMAGE_SIZE))

        # Grid lines
        for grid_y in range(_GRID_SIZE + 1):
            y = min(grid_y * _CELL_SIZE, _IMAGE_SIZE - 1)
            self._fill_rect(pixels, 0, y, _IMAGE_SIZE, 1, (160, 166, 157))
        for grid_x in range(_GRID_SIZE + 1):
            x = min(grid_x * _CELL_SIZE, _IMAGE_SIZE - 1)
            self._fill_rect(pixels, x, 0, 1, _IMAGE_SIZE, (160, 166, 157))

        for sym, (sx, sy) in self._symbol_positions.items():
            glyph = _GLYPHS[sym]
            start_x = sx * _CELL_SIZE + 5
            start_y = sy * _CELL_SIZE + 4
            for r_idx, row in enumerate(glyph):
                for c_idx, val in enumerate(row):
                    if val == 1:
                        self._set_pixel(pixels, start_x + c_idx, start_y + r_idx, _SYMBOL_COLOR)

        # Render Agent: Blue square
        ax, ay = self._agent_position
        self._fill_rect(
            pixels,
            ax * _CELL_SIZE + 4,
            ay * _CELL_SIZE + 4,
            _CELL_SIZE - 8,
            _CELL_SIZE - 8,
            (45, 92, 210),
        )
        # Orientation indicator (4x4 yellow block inside agent body)
        dx, dy = _DIRECTIONS[self._orientation]
        eye_x = ax * _CELL_SIZE + 6 + dx * 2
        eye_y = ay * _CELL_SIZE + 6 + dy * 2
        self._fill_rect(pixels, eye_x, eye_y, 4, 4, (255, 230, 64))

        return PixelObservation(
            width=_IMAGE_SIZE,
            height=_IMAGE_SIZE,
            rgb=bytes(pixels),
            task=f"Touch symbol {self._target_symbol}.",
            goal=GoalSpec(
                GoalID.SYMBOL_A if self._target_symbol == "A" else GoalID.SYMBOL_B
            ),
        )

    @staticmethod
    def _fill_rect(
        pixels: bytearray,
        x: int,
        y: int,
        width: int,
        height: int,
        color: tuple[int, int, int],
    ) -> None:
        row_pixels = bytes(color) * width
        for row in range(y, y + height):
            offset = (row * _IMAGE_SIZE + x) * 3
            pixels[offset : offset + len(row_pixels)] = row_pixels

    @staticmethod
    def _set_pixel(
        pixels: bytearray, x: int, y: int, color: tuple[int, int, int]
    ) -> None:
        offset = (y * _IMAGE_SIZE + x) * 3
        pixels[offset : offset + 3] = bytes(color)
