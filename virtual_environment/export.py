"""Model packaging and portable containerized export pipeline.

Packages a validated model checkpoint, standalone inference entry point,
lineage manifest with SHA-256 checksums, and container specifications
for clean, isolated execution without modifying host Python environments.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from .goals import GOAL_IDS, GOAL_SCHEMA_VERSION


DOCKERFILE_TEMPLATE = """# Standalone inference runtime for Virtual AI Learning Environment
FROM python:3.12-slim

WORKDIR /app

# Install runtime dependencies only
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy model artifacts and inference runtime
COPY model.pt /app/model.pt
COPY manifest.json /app/manifest.json
COPY inference.py /app/inference.py

ENTRYPOINT ["python", "inference.py"]
"""

STANDALONE_INFERENCE_CODE = """\"\"\"Standalone inference runner for exported model checkpoints.\"\"\"

import json
from pathlib import Path
import torch
import torch.nn as nn


class StandalonePixelPolicy(nn.Module):
    def __init__(self, num_actions: int = 7):
        super().__init__()
        self.goal_conditioned = False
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
        self.goal_encoder = nn.Linear(3, 128, bias=False)
        self.policy_head = nn.Linear(128, num_actions)
        self.value_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        centered = (x - x.mean(dim=(2, 3), keepdim=True)) * 10.0
        latent = self.features(centered) + self.goal_encoder(goal)
        return self.policy_head(latent)


ACTIONS = [
    "look_left",
    "look_right",
    "move_backward",
    "move_forward",
    "move_left",
    "move_right",
    "touch",
]


def load_model(checkpoint_path: str = "model.pt") -> StandalonePixelPolicy:
    model = StandalonePixelPolicy()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    policy_config = ckpt.get("policy_config", {})
    model.goal_conditioned = bool(policy_config.get("goal_conditioned", False))
    incompatible = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if incompatible.unexpected_keys or set(incompatible.missing_keys) - {"goal_encoder.weight"}:
        raise ValueError("Checkpoint architecture is incompatible with this inference runtime.")
    if model.goal_conditioned and incompatible.missing_keys:
        raise ValueError("Goal-conditioned checkpoint is missing goal encoder weights.")
    model.eval()
    return model


GOAL_IDS = [
    "highlighted_target",
    "symbol_a",
    "symbol_b",
]


def predict_action(
    model: StandalonePixelPolicy,
    rgb_bytes: bytes,
    width: int = 128,
    height: int = 128,
    goal_id: str | None = None,
) -> str:
    tensor = torch.frombuffer(bytearray(rgb_bytes), dtype=torch.uint8)
    tensor = tensor.view(height, width, 3).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    if model.goal_conditioned and goal_id is None:
        raise ValueError("A goal-conditioned model requires goal_id.")
    if goal_id is not None and goal_id not in GOAL_IDS:
        raise ValueError(f"Unknown goal_id: {goal_id}")
    goal = torch.zeros((1, len(GOAL_IDS)), dtype=torch.float32)
    if model.goal_conditioned and goal_id is not None:
        goal[0, GOAL_IDS.index(goal_id)] = 1.0
    with torch.no_grad():
        logits = model(tensor, goal)
        action_idx = int(torch.argmax(logits, dim=-1).item())
    return ACTIONS[action_idx]


if __name__ == "__main__":
    manifest_path = Path("manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        print(f"Loaded exported model: {manifest.get('model_name', 'PixelPolicy')}")
        print(f"Checksum (SHA-256): {manifest.get('checkpoint_sha256')}")
        print(f"Hardware target: {manifest.get('hardware_target')}")
    else:
        print("Inference runtime ready.")
"""


def _compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_model_package(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    evaluation_report: dict[str, Any] | None = None,
    license_name: str = "MIT",
) -> dict[str, Any]:
    """Packages a trained checkpoint into a self-contained portable distribution."""
    import torch

    ckpt = Path(checkpoint_path).expanduser().resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    target_ckpt = out / "model.pt"
    shutil.copy2(ckpt, target_ckpt)
    sha256_hash = _compute_sha256(target_ckpt)
    checkpoint = torch.load(target_ckpt, map_location="cpu")
    policy_config = checkpoint.get("policy_config", {})
    goal_conditioned = bool(policy_config.get("goal_conditioned", False))

    (out / "inference.py").write_text(STANDALONE_INFERENCE_CODE, encoding="utf-8")
    (out / "Dockerfile").write_text(DOCKERFILE_TEMPLATE, encoding="utf-8")

    manifest = {
        "model_name": "SensorimotorPixelPolicy",
        "checkpoint_file": "model.pt",
        "checkpoint_sha256": sha256_hash,
        "input_contract": {
            "type": "rgb_pixels",
            "dimensions": [128, 128, 3],
            "encoding": "row-major uint8 bytes",
            "goal": {
                "schema_version": GOAL_SCHEMA_VERSION,
                "encoding": "one_hot",
                "ids": list(GOAL_IDS),
                "required": goal_conditioned,
            },
        },
        "output_contract": {
            "type": "discrete_action",
            "vocabulary": [
                "look_left",
                "look_right",
                "move_backward",
                "move_forward",
                "move_left",
                "move_right",
                "touch",
            ],
        },
        "hardware_target": "x86_64 CPU (PyTorch 2.x)",
        "policy_config": policy_config,
        "goal_conditioned": goal_conditioned,
        "goal_schema_version": policy_config.get("goal_schema_version"),
        "license": license_name,
        "evaluation_summary": evaluation_report or {},
    }

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme_content = f"""# Exported Model Artifact: SensorimotorPixelPolicy

- **Checksum (SHA-256):** `{sha256_hash}`
- **License:** {license_name}
- **Target:** CPU Inference Runtime

## Run with Docker

```sh
docker build -t sensorimotor-policy:v1 .
docker run --rm sensorimotor-policy:v1
```

## Run Locally with Python

```python
from inference import load_model, predict_action

model = load_model("model.pt")
# Goal-conditioned packages require the current goal ID:
# action = predict_action(model, observation.rgb, goal_id="symbol_a")
```
"""
    (out / "README.md").write_text(readme_content, encoding="utf-8")
    return manifest
