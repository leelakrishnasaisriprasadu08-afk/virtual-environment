"""The from-scratch neural learner implementation.

Implements the Learner protocol with act() and update(), operating strictly
on raw PixelObservation inputs with no access to privileged simulator state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings
import torch
import torch.optim as optim

from .models import PixelPolicyNetwork
from ..goals import GOAL_SCHEMA_VERSION, GOAL_VECTOR_SIZE
from ..world import (
    ACTION_SCHEMA_VERSION,
    OBSERVATION_SCHEMA_VERSION,
    Action,
    PixelObservation,
    _ACTIONS,
)


_ACTION_LIST: list[Action] = sorted(_ACTIONS)
_ACTION_TO_INDEX: dict[Action, int] = {act: idx for idx, act in enumerate(_ACTION_LIST)}
_INDEX_TO_ACTION: dict[int, Action] = {idx: act for idx, act in enumerate(_ACTION_LIST)}


@dataclass
class TrajectoryStep:
    state_tensor: torch.Tensor
    goal_tensor: torch.Tensor
    action_index: int
    log_prob: torch.Tensor
    value: torch.Tensor
    reward: float
    done: bool


@dataclass
class TrajectoryBatch:
    steps: list[TrajectoryStep] = field(default_factory=list)

    def add(self, step: TrajectoryStep) -> None:
        self.steps.append(step)

    def clear(self) -> None:
        self.steps.clear()

    def __len__(self) -> int:
        return len(self.steps)


class Learner:
    """An autonomous visual RL agent that updates its weights purely from interaction."""

    name = "from-scratch-neural-agent"

    def __init__(
        self,
        learning_rate: float = 3e-4,
        gamma: float = 0.95,
        value_coef: float = 0.5,
        entropy_coef: float = 0.005,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        ppo_epochs: int = 4,
        minibatch_size: int = 128,
        target_kl: float | None = 0.02,
        device: str | torch.device = "cpu",
        goal_conditioned: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.goal_conditioned = goal_conditioned
        self.gamma = gamma
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.target_kl = target_kl

        self.network = PixelPolicyNetwork(num_actions=len(_ACTION_LIST)).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)

        # In-memory episode buffer for current rollout
        self.current_trajectory = TrajectoryBatch()
        self.step_count = 0

    def act(
        self,
        observation: PixelObservation,
        record: bool = False,
        deterministic: bool = False,
    ) -> Action:
        """Selects an action from the observation.

        If record is True, records the transition step in the current trajectory.
        """
        state_tensor = PixelPolicyNetwork.obs_to_tensor(
            observation.rgb, observation.width, observation.height, device=self.device
        )
        if self.goal_conditioned and observation.goal is None:
            raise ValueError("Goal-conditioned policy requires a structured goal.")
        goal_values = (
            observation.goal.to_vector()
            if self.goal_conditioned and observation.goal is not None
            else (0.0,) * GOAL_VECTOR_SIZE
        )
        goal_tensor = torch.tensor(
            [goal_values], dtype=torch.float32, device=self.device
        )

        with torch.no_grad():
            distribution, value = self.network.get_action_distribution(
                state_tensor, goal_tensor
            )
            if deterministic:
                action_idx = int(torch.argmax(distribution.logits, dim=-1).item())
                log_prob = distribution.log_prob(torch.tensor(action_idx, device=self.device))
            else:
                action_tensor = distribution.sample()
                action_idx = int(action_tensor.item())
                log_prob = distribution.log_prob(action_tensor)

        if record:
            self.current_trajectory.add(
                TrajectoryStep(
                    state_tensor=state_tensor,
                    goal_tensor=goal_tensor,
                    action_index=action_idx,
                    log_prob=log_prob,
                    value=value,
                    reward=0.0,  # Populated via record_feedback
                    done=False,
                )
            )

        self.step_count += 1
        return _INDEX_TO_ACTION[action_idx]

    def record_feedback(self, reward: float, done: bool) -> None:
        """Attaches reward and done flag to the most recent recorded step."""
        if self.current_trajectory.steps:
            last = self.current_trajectory.steps[-1]
            last.reward = reward
            last.done = done

    def update(self, batch: TrajectoryBatch | None = None) -> dict[str, float]:
        """Performs a PPO update with GAE on the collected trajectory batch."""
        trajectory = batch if batch is not None else self.current_trajectory
        if len(trajectory) == 0:
            return {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # 1. Compute Generalized Advantage Estimation (GAE) and returns
        rewards = [step.reward for step in trajectory.steps]
        dones = [step.done for step in trajectory.steps]
        old_values = torch.stack([step.value.squeeze(-1) for step in trajectory.steps]).detach()
        old_log_probs = torch.stack([step.log_prob.squeeze(-1) for step in trajectory.steps]).detach()

        advantages_list: list[float] = [0.0] * len(trajectory)
        gae = 0.0
        for t in reversed(range(len(trajectory))):
            if dones[t]:
                next_value = 0.0
                gae = 0.0
            elif t + 1 < len(trajectory):
                next_value = float(old_values[t + 1].item())
            else:
                next_value = 0.0
            delta = rewards[t] + self.gamma * next_value - float(old_values[t].item())
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages_list[t] = gae

        advantages_raw = torch.tensor(advantages_list, dtype=torch.float32, device=self.device)
        returns_tensor = advantages_raw + old_values

        # Only normalize when returns actually vary; otherwise normalizing on an
        # all-zero failed batch amplifies critic noise into the policy.
        advantages = advantages_raw
        if (
            len(advantages) > 1
            and returns_tensor.std() > 1e-6
            and advantages.std() > 1e-6
        ):
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 2. Stack states, goals, and actions once
        states = torch.cat([step.state_tensor for step in trajectory.steps], dim=0)
        goals = torch.cat([step.goal_tensor for step in trajectory.steps], dim=0)
        actions = torch.tensor([step.action_index for step in trajectory.steps], device=self.device)

        # 3. PPO clipped surrogate optimization across multiple epochs
        total_loss = torch.tensor(0.0, device=self.device)
        policy_loss = torch.tensor(0.0, device=self.device)
        value_loss = torch.tensor(0.0, device=self.device)
        entropy = torch.tensor(0.0, device=self.device)

        n_samples = len(trajectory)
        mb_size = max(1, min(self.minibatch_size, n_samples))
        approx_kl = 0.0

        for _ in range(max(1, self.ppo_epochs)):
            perm = torch.randperm(n_samples, device=self.device)
            stop_early = False
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                distribution, values = self.network.get_action_distribution(
                    states[idx], goals[idx]
                )
                log_probs = distribution.log_prob(actions[idx])
                entropy = distribution.entropy().mean()

                log_ratio = log_probs - old_log_probs[idx]
                ratios = torch.exp(log_ratio)
                surr1 = ratios * advantages[idx]
                surr2 = (
                    torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * advantages[idx]
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((values - returns_tensor[idx]) ** 2).mean()
                total_loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratios - 1.0) - log_ratio).mean().item())
                if self.target_kl is not None and approx_kl > self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        # Clear local buffer
        if batch is None:
            self.current_trajectory.clear()

        return {
            "total_loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
            "approx_kl": approx_kl,
            "mean_return": float(returns_tensor.mean().item()),
        }

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        """Saves model weights, optimizer state, and training metadata to disk."""
        target_path = Path(path).expanduser()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "step_count": self.step_count,
            "policy_config": {
                "goal_conditioned": self.goal_conditioned,
                "goal_schema_version": GOAL_SCHEMA_VERSION,
                "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
                "action_schema_version": ACTION_SCHEMA_VERSION,
            },
            "hyperparameters": {
                "gamma": self.gamma,
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
            },
            "metadata": metadata or {},
        }
        torch.save(checkpoint, target_path)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Loads model weights and returns stored metadata."""
        target_path = Path(path).expanduser()
        checkpoint = torch.load(target_path, map_location=self.device)
        policy_config = checkpoint.get("policy_config", {})
        checkpoint_is_goal_conditioned = bool(
            policy_config.get("goal_conditioned", False)
        )
        if checkpoint_is_goal_conditioned != self.goal_conditioned:
            raise ValueError(
                "Checkpoint goal-conditioning mode does not match this learner."
            )
        if (
            checkpoint_is_goal_conditioned
            and policy_config.get("goal_schema_version") != GOAL_SCHEMA_VERSION
        ):
            raise ValueError("Checkpoint uses an incompatible goal schema version.")
        expected_versions = {
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "action_schema_version": ACTION_SCHEMA_VERSION,
        }
        for key, expected in expected_versions.items():
            saved_version = policy_config.get(key)
            if saved_version is not None and saved_version != expected:
                raise ValueError(f"Checkpoint uses an incompatible {key}.")

        incompatible = self.network.load_state_dict(
            checkpoint["model_state_dict"], strict=False
        )
        if incompatible.unexpected_keys or set(incompatible.missing_keys) - {
            "goal_encoder.weight"
        }:
            raise ValueError(
                "Checkpoint architecture is incompatible with this learner."
            )
        if checkpoint_is_goal_conditioned and incompatible.missing_keys:
            raise ValueError("Goal-conditioned checkpoint is missing goal weights.")
        if "goal_encoder.weight" in incompatible.missing_keys:
            warnings.warn(
                "Loaded a legacy pixels-only checkpoint; the new goal encoder is "
                "initialized independently and optimizer state was reset.",
                UserWarning,
                stacklevel=2,
            )
        if "optimizer_state_dict" in checkpoint:
            if "goal_encoder.weight" not in incompatible.missing_keys:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.step_count = checkpoint.get("step_count", 0)
        return checkpoint.get("metadata", {})
