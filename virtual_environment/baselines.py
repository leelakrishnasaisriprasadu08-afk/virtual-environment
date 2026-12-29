"""Transparent baselines for the sensorimotor visual environment.

Provides a random exploration policy and a deterministic visual heuristic policy.
Both policies consume strictly the public PixelObservation without reading
any hidden simulator attributes, seeds, or privileged metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Protocol

from .world import Action, PixelObservation, SensorimotorWorld, _ACTIONS, _DIRECTIONS


class Policy(Protocol):
    """Protocol for an agent policy operating on pixel observations."""

    name: str

    def act(self, observation: PixelObservation) -> Action: ...
    def reset(self) -> None: ...


class RandomPolicy:
    """Selects actions uniformly at random."""

    name = "random-baseline"

    def __init__(self, seed: int | None = None) -> None:
        self._random = random.Random(seed)
        self._action_list: list[Action] = sorted(_ACTIONS)

    def act(self, observation: PixelObservation) -> Action:
        del observation
        return self._random.choice(self._action_list)

    def reset(self) -> None:
        pass


class ScriptedVisualPolicy:
    """A transparent visual heuristic policy that parses raw RGB pixels.

    Locates the agent (blue), orientation (yellow), and target (red) strictly
    from the raw pixel buffer, computes an optimal approach path, and triggers
    touch when facing the target. Exposes zero access to hidden simulator state.
    """

    name = "scripted-heuristic"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        pass

    @staticmethod
    def _parse_scene_from_pixels(
        rgb: bytes, width: int, height: int
    ) -> tuple[tuple[int, int], int, tuple[int, int]]:
        """Parses grid positions and orientation strictly from rendered RGB bytes."""
        cell_size = 16
        grid_size = width // cell_size

        agent_pos: tuple[int, int] | None = None
        target_pos: tuple[int, int] | None = None
        yellow_pixel_loc: tuple[int, int] | None = None

        # Sample cell centers (cell_x * 16 + 8, cell_y * 16 + 8)
        for gy in range(grid_size):
            for gx in range(grid_size):
                cx = gx * cell_size + cell_size // 2
                cy = gy * cell_size + cell_size // 2
                idx = (cy * width + cx) * 3
                r, g, b = rgb[idx], rgb[idx + 1], rgb[idx + 2]

                # Target color is (220, 48, 48)
                if r > 180 and g < 100 and b < 100:
                    target_pos = (gx, gy)
                # Agent color is (45, 92, 210); orientation eye (255, 230, 64) may overlap center
                elif (r < 80 and g < 120 and b > 180) or (r > 200 and g > 180 and b < 100):
                    agent_pos = (gx, gy)

        if agent_pos is None or target_pos is None:
            # Fallback if parsing fails for any reason
            return ((0, 0), 0, (0, 0))

        # Detect orientation from yellow pixel (255, 230, 64) around agent center
        center_x = agent_pos[0] * cell_size + cell_size // 2
        center_y = agent_pos[1] * cell_size + cell_size // 2

        orientation = 0
        for d_idx, (dx, dy) in enumerate(_DIRECTIONS):
            px = center_x + dx * 3
            py = center_y + dy * 3
            if 0 <= px < width and 0 <= py < height:
                idx = (py * width + px) * 3
                r, g, b = rgb[idx], rgb[idx + 1], rgb[idx + 2]
                if r > 200 and g > 180 and b < 100:
                    orientation = d_idx
                    break

        return agent_pos, orientation, target_pos

    def act(self, observation: PixelObservation) -> Action:
        agent_pos, orientation, target_pos = self._parse_scene_from_pixels(
            observation.rgb, observation.width, observation.height
        )

        ax, ay = agent_pos
        tx, ty = target_pos
        dx = tx - ax
        dy = ty - ay
        dist = abs(dx) + abs(dy)

        facing_dx, facing_dy = _DIRECTIONS[orientation]

        # If adjacent to target
        if dist == 1:
            if (facing_dx, facing_dy) == (dx, dy):
                return "touch"
            # Turn towards the target
            target_orientation = _DIRECTIONS.index((dx, dy))
            # Determine shortest turn direction
            diff = (target_orientation - orientation) % 4
            if diff == 1:
                return "look_right"
            elif diff == 3:
                return "look_left"
            else:
                return "look_right"

        # Not adjacent: navigate closer
        # Prefer moving along the larger offset
        if abs(dx) >= abs(dy) and dx != 0:
            desired_step = (1 if dx > 0 else -1, 0)
        else:
            desired_step = (0, 1 if dy > 0 else -1)

        # Match desired step with movement action relative to orientation
        if desired_step == (facing_dx, facing_dy):
            return "move_forward"
        elif desired_step == (-facing_dx, -facing_dy):
            return "move_backward"
        elif desired_step == _DIRECTIONS[(orientation - 1) % 4]:
            return "move_left"
        elif desired_step == _DIRECTIONS[(orientation + 1) % 4]:
            return "move_right"

        return "move_forward"


class ScriptedSymbolPolicy:
    """A task-aware visual heuristic baseline for the Level 2 SymbolWorld.

    Parses the requested symbol from the observation goal or task string,
    identifies glyph 'A' vs 'B' from raw visual bitmap pixels, computes the
    shortest path to the requested symbol, and triggers touch while avoiding distractors.
    """

    name = "scripted-symbol-heuristic"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        pass

    @staticmethod
    def _parse_scene_from_pixels(
        rgb: bytes, width: int, height: int, requested_sym: str
    ) -> tuple[tuple[int, int], int, tuple[int, int]]:
        cell_size = 16
        grid_size = width // cell_size
        agent_pos: tuple[int, int] | None = None
        target_pos: tuple[int, int] | None = None

        for gy in range(grid_size):
            for gx in range(grid_size):
                cx = gx * cell_size + cell_size // 2
                cy = gy * cell_size + cell_size // 2
                idx = (cy * width + cx) * 3
                r, g, b = rgb[idx], rgb[idx + 1], rgb[idx + 2]
                if (r < 80 and g < 120 and b > 180) or (r > 200 and g > 180 and b < 100):
                    agent_pos = (gx, gy)

                # Check glyph area for red symbol pixels (220, 48, 48)
                glyph_sample_idx = ((gy * 16 + 5) * width + (gx * 16 + 5)) * 3
                if rgb[glyph_sample_idx] > 180 and rgb[glyph_sample_idx + 1] < 100:
                    # In 5x7 font:
                    # 'A' has crossbar at row 3: pixel (gx*16 + 7, gy*16 + 7) is red (r > 180)
                    # 'B' has hollow space at row 3 col 2: pixel (gx*16 + 7, gy*16 + 7) is background
                    crossbar_idx = ((gy * 16 + 7) * width + (gx * 16 + 7)) * 3
                    is_sym_a = rgb[crossbar_idx] > 180 and rgb[crossbar_idx + 1] < 100
                    detected_sym = "A" if is_sym_a else "B"
                    if detected_sym == requested_sym:
                        target_pos = (gx, gy)

        if agent_pos is None or target_pos is None:
            return ((0, 0), 0, (0, 0))

        # Detect orientation from yellow pixel (255, 230, 64)
        center_x = agent_pos[0] * cell_size + cell_size // 2
        center_y = agent_pos[1] * cell_size + cell_size // 2
        orientation = 0
        for d_idx, (dx, dy) in enumerate(_DIRECTIONS):
            px = center_x + dx * 3
            py = center_y + dy * 3
            if 0 <= px < width and 0 <= py < height:
                idx = (py * width + px) * 3
                if rgb[idx] > 200 and rgb[idx + 1] > 180 and rgb[idx + 2] < 100:
                    orientation = d_idx
                    break

        return agent_pos, orientation, target_pos

    def act(self, observation: PixelObservation) -> Action:
        requested_sym = "A"
        if hasattr(observation, "goal") and observation.goal is not None:
            from .goals import GoalID
            if getattr(observation.goal, "goal_id", None) == GoalID.SYMBOL_B:
                requested_sym = "B"
        elif "B" in getattr(observation, "task", ""):
            requested_sym = "B"

        agent_pos, orientation, target_pos = self._parse_scene_from_pixels(
            observation.rgb, observation.width, observation.height, requested_sym
        )

        ax, ay = agent_pos
        tx, ty = target_pos
        dx = tx - ax
        dy = ty - ay
        dist = abs(dx) + abs(dy)
        facing_dx, facing_dy = _DIRECTIONS[orientation]

        if dist == 1:
            if (facing_dx, facing_dy) == (dx, dy):
                return "touch"
            target_orientation = _DIRECTIONS.index((dx, dy))
            diff = (target_orientation - orientation) % 4
            return "look_right" if diff == 1 else "look_left"

        if abs(dx) >= abs(dy) and dx != 0:
            desired_step = (1 if dx > 0 else -1, 0)
        else:
            desired_step = (0, 1 if dy > 0 else -1)

        if desired_step == (facing_dx, facing_dy):
            return "move_forward"
        elif desired_step == (-facing_dx, -facing_dy):
            return "move_backward"
        elif desired_step == _DIRECTIONS[(orientation - 1) % 4]:
            return "move_left"
        elif desired_step == _DIRECTIONS[(orientation + 1) % 4]:
            return "move_right"

        return "move_forward"


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    success: bool
    steps: int
    reward: float
    duration_ms: float


@dataclass(frozen=True)
class BenchmarkReport:
    policy_name: str
    total_episodes: int
    success_rate: float
    mean_steps: float
    mean_reward: float
    mean_step_latency_ms: float
    episodes: list[EpisodeResult]


def benchmark_policy(
    policy: Policy,
    world: SensorimotorWorld,
    seeds: list[int] | range,
) -> BenchmarkReport:
    """Evaluates a policy on a fixed set of seeds and collects reproducible metrics."""
    episodes: list[EpisodeResult] = []
    total_steps = 0
    total_time_ms = 0.0

    for seed in seeds:
        policy.reset()
        obs = world.reset(seed=seed)
        done = False
        steps = 0
        total_reward = 0.0
        start_time = time.perf_counter()

        while not done:
            action = policy.act(obs)
            obs, reward, done, info = world.step(action)
            steps += 1
            total_reward += reward
            if done:
                break

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        total_steps += steps
        total_time_ms += elapsed_ms

        episodes.append(
            EpisodeResult(
                seed=seed,
                success=bool(info.get("success", False)),
                steps=steps,
                reward=total_reward,
                duration_ms=elapsed_ms,
            )
        )

    num_episodes = len(episodes)
    success_count = sum(1 for ep in episodes if ep.success)
    mean_steps = sum(ep.steps for ep in episodes) / num_episodes if num_episodes else 0.0
    mean_reward = sum(ep.reward for ep in episodes) / num_episodes if num_episodes else 0.0
    mean_latency = total_time_ms / total_steps if total_steps > 0 else 0.0

    return BenchmarkReport(
        policy_name=policy.name,
        total_episodes=num_episodes,
        success_rate=success_count / num_episodes if num_episodes else 0.0,
        mean_steps=mean_steps,
        mean_reward=mean_reward,
        mean_step_latency_ms=mean_latency,
        episodes=episodes,
    )
