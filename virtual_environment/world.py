"""A deterministic pixel-observation world for the first sensorimotor task."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Literal

from .goals import GoalID, GoalSpec


OBSERVATION_SCHEMA_VERSION = "2.0"
ACTION_SCHEMA_VERSION = "1.0"


Action = Literal[
    "look_left",
    "look_right",
    "move_forward",
    "move_backward",
    "move_left",
    "move_right",
    "touch",
]

_ACTIONS = frozenset(
    {
        "look_left",
        "look_right",
        "move_forward",
        "move_backward",
        "move_left",
        "move_right",
        "touch",
    }
)
_DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
_GRID_SIZE = 8
_CELL_SIZE = 16
_IMAGE_SIZE = _GRID_SIZE * _CELL_SIZE
_MAX_STEPS = 64


@dataclass(frozen=True)
class PixelObservation:
    width: int
    height: int
    rgb: bytes
    task: str
    goal: GoalSpec | None = None


class SensorimotorWorld:
    """Learn to find and touch a highlighted target using rendered pixels."""

    def __init__(
        self,
        reward_shaping: bool = False,
        shaping_scale: float = 0.05,
        step_penalty: float = 0.01,
        missed_touch_penalty: float = 0.0,
    ) -> None:
        self._random = random.Random()
        self._agent_position = (0, 0)
        self._target_position = (0, 0)
        self._orientation = 0
        self._steps = 0
        self._done = False
        self._reward_shaping = reward_shaping
        self._shaping_scale = shaping_scale
        self._step_penalty = step_penalty
        self._missed_touch_penalty = missed_touch_penalty

    def reset(self, seed: int | None = None) -> PixelObservation:
        self._random = random.Random(seed)
        self._agent_position = (
            self._random.randrange(_GRID_SIZE),
            self._random.randrange(_GRID_SIZE),
        )
        while True:
            target = (
                self._random.randrange(_GRID_SIZE),
                self._random.randrange(_GRID_SIZE),
            )
            distance = abs(target[0] - self._agent_position[0]) + abs(
                target[1] - self._agent_position[1]
            )
            if distance >= 3:
                self._target_position = target
                break

        self._orientation = self._random.randrange(len(_DIRECTIONS))
        self._steps = 0
        self._done = False
        return self._observation()

    def step(self, action: Action) -> tuple[PixelObservation, float, bool, dict[str, bool]]:
        if not isinstance(action, str) or action not in _ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self._done:
            raise RuntimeError("Episode is complete; call reset() before stepping again.")

        self._steps += 1
        reward = 0.0
        success = False
        prev_dist = abs(self._target_position[0] - self._agent_position[0]) + abs(
            self._target_position[1] - self._agent_position[1]
        )
        if action == "look_left":
            self._orientation = (self._orientation - 1) % len(_DIRECTIONS)
        elif action == "look_right":
            self._orientation = (self._orientation + 1) % len(_DIRECTIONS)
        elif action == "touch":
            dx, dy = _DIRECTIONS[self._orientation]
            if (
                self._agent_position[0] + dx,
                self._agent_position[1] + dy,
            ) == self._target_position:
                reward = 1.0
                success = True
                self._done = True
        else:
            dx, dy = self._movement_delta(action)
            next_position = (self._agent_position[0] + dx, self._agent_position[1] + dy)
            if 0 <= next_position[0] < _GRID_SIZE and 0 <= next_position[1] < _GRID_SIZE:
                self._agent_position = next_position

        if self._reward_shaping and not success:
            new_dist = abs(self._target_position[0] - self._agent_position[0]) + abs(
                self._target_position[1] - self._agent_position[1]
            )
            reward += self._shaping_scale * (prev_dist - new_dist) - self._step_penalty
            if action == "touch":
                reward -= self._missed_touch_penalty

        if self._steps >= _MAX_STEPS:
            self._done = True

        info = {"success": success}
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
        for grid_y in range(_GRID_SIZE + 1):
            y = min(grid_y * _CELL_SIZE, _IMAGE_SIZE - 1)
            self._fill_rect(pixels, 0, y, _IMAGE_SIZE, 1, (160, 166, 157))
        for grid_x in range(_GRID_SIZE + 1):
            x = min(grid_x * _CELL_SIZE, _IMAGE_SIZE - 1)
            self._fill_rect(pixels, x, 0, 1, _IMAGE_SIZE, (160, 166, 157))

        target_x, target_y = self._target_position
        self._fill_rect(
            pixels,
            target_x * _CELL_SIZE + 4,
            target_y * _CELL_SIZE + 4,
            _CELL_SIZE - 8,
            _CELL_SIZE - 8,
            (220, 48, 48),
        )

        agent_x, agent_y = self._agent_position
        self._fill_rect(
            pixels,
            agent_x * _CELL_SIZE + 4,
            agent_y * _CELL_SIZE + 4,
            _CELL_SIZE - 8,
            _CELL_SIZE - 8,
            (45, 92, 210),
        )
        dx, dy = _DIRECTIONS[self._orientation]
        eye_x = agent_x * _CELL_SIZE + 6 + dx * 2
        eye_y = agent_y * _CELL_SIZE + 6 + dy * 2
        self._fill_rect(pixels, eye_x, eye_y, 4, 4, (255, 230, 64))

        return PixelObservation(
            width=_IMAGE_SIZE,
            height=_IMAGE_SIZE,
            rgb=bytes(pixels),
            task="Touch the highlighted target.",
            goal=GoalSpec(GoalID.HIGHLIGHTED_TARGET),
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
