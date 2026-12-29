"""Neural policy and value networks for pixel-based reinforcement learning."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from ..goals import GOAL_VECTOR_SIZE

class SpatialSoftmax(nn.Module):
    """Differentiable 2D spatial soft-argmax extracting (x, y) feature coordinates."""

    def __init__(self, height: int = 8, width: int = 8) -> None:
        super().__init__()
        self.height = height
        self.width = width
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, h, w = features.shape
        if h != self.height or w != self.width:
            raise ValueError(f"Expected ({self.height}, {self.width}) map, got ({h}, {w}).")
        weights = torch.softmax(features.reshape(batch, channels, h * w), dim=-1)
        expected_x = (weights * self.pos_x).sum(dim=-1)
        expected_y = (weights * self.pos_y).sum(dim=-1)
        return torch.cat([expected_x, expected_y], dim=-1)


class PixelPolicyNetwork(nn.Module):
    """A pixel Actor-Critic network with an optional structured-goal input."""

    def __init__(self, num_actions: int = 7) -> None:
        super().__init__()
        self.num_actions = num_actions

        # Feature extractor for 128x128 RGB images (8x8 grid of 16x16 cells).
        # 98.5% of each rendered frame is uniform grey floor; mean-centering with
        # contrast scaling in forward() + GroupNorm lets the CNN see the 1.5%
        # signal (agent, 4x4 orientation eye, target/glyphs) reliably.
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=4, padding=0),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=4, padding=0),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

        self.goal_encoder = nn.Linear(GOAL_VECTOR_SIZE, 128, bias=False)

        # Actor head: outputs logits over discrete actions
        self.policy_head = nn.Linear(128, num_actions)

        # Critic head: outputs state value baseline V(s)
        self.value_head = nn.Linear(128, 1)

        self.init_weights()

    def init_weights(self) -> None:
        """Explicit random orthogonal initialization (zero pre-trained weights)."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(module.weight, gain=1.414)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        # Smaller gain for policy head to encourage initial uniform exploration
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)

    def forward(
        self, x: torch.Tensor, goal: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, state_value)."""
        centered = (x - x.mean(dim=(2, 3), keepdim=True)) * 10.0
        latent = self.features(centered)
        if goal is None:
            goal = torch.zeros(
                (x.shape[0], GOAL_VECTOR_SIZE),
                dtype=latent.dtype,
                device=latent.device,
            )
        if goal.shape != (x.shape[0], GOAL_VECTOR_SIZE):
            raise ValueError(
                f"Goal tensor must have shape ({x.shape[0]}, {GOAL_VECTOR_SIZE})."
            )
        latent = latent + self.goal_encoder(goal)
        logits = self.policy_head(latent)
        value = self.value_head(latent)
        return logits, value

    def get_action_distribution(
        self, x: torch.Tensor, goal: torch.Tensor | None = None
    ) -> tuple[Categorical, torch.Tensor]:
        logits, value = self.forward(x, goal)
        distribution = Categorical(logits=logits)
        return distribution, value.squeeze(-1)

    @staticmethod
    def obs_to_tensor(rgb_bytes: bytes, width: int, height: int, device: torch.device | None = None) -> torch.Tensor:
        """Converts raw RGB byte buffer into a normalized (1, 3, H, W) PyTorch float tensor."""
        tensor = torch.frombuffer(bytearray(rgb_bytes), dtype=torch.uint8)
        tensor = tensor.view(height, width, 3).permute(2, 0, 1).contiguous()
        tensor = tensor.unsqueeze(0).to(dtype=torch.float32, device=device) / 255.0
        return tensor
