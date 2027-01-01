"""FastAPI backend connecting the React Digital World UI to Python worlds & schemas.

Serves:
- All 100 levels (L1-L15 Foundation, L16-L40 Intermediate, L41-L100 multi-path)
- All 6 governance schemas via SandboxedEnclave + WorldAccessSchema
- Exact 128x128 RGB world frames encoded as lossless PNG data URLs (stdlib zlib)
"""

from __future__ import annotations

import base64
from dataclasses import asdict
import os
from pathlib import Path
import struct
import zlib
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

from .artifact_registry import ArtifactRegistry, RegistrySecurityError
from .certification import ManifestVerificationError
from .governance import SandboxedEnclave, WorldAccessSchema, get_containment_capabilities
from .independent_verifier import independently_verify_experiment
from .specialization_worlds import list_tracks, stage_for_level
from .trainer import make_world_for_level
from .world import Action, _ACTIONS

registry = ArtifactRegistry(
    root_dir=os.environ.get("VE_ARTIFACT_REGISTRY_DIR", "artifacts_registry"),
    signing_secret=os.environ.get("VE_REGISTRY_SECRET", "local-dev-only-secret-change-in-prod"),
)


app = FastAPI(title="Virtual AI Learning Environment API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _rgb_to_png_data_url(rgb: bytes, width: int, height: int) -> str:
    """Encodes raw row-major RGB bytes into a PNG data URL using stdlib only."""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG filter type 0 (None)
        raw.extend(rgb[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    b64 = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{b64}"


class SessionState:
    def __init__(self) -> None:
        self.level: int = 1
        self.track: str = "agentic"
        self.seed: int = 42
        self.total_reward: float = 0.0
        self.done: bool = False
        self.world: Any = make_world_for_level(1)
        self.enclave: SandboxedEnclave = SandboxedEnclave(certified_mastery_level=1)
        self.access: WorldAccessSchema = WorldAccessSchema(self.world, self.enclave)
        self.access.reset(seed=42)

    def reset(self, level: int, track: str, seed: int) -> dict[str, Any]:
        self.level = level
        self.track = track
        self.seed = seed
        self.total_reward = 0.0
        self.done = False
        self.world = make_world_for_level(level, track=track)
        # Preserve server-owned enclave certification; clients can never elevate it via reset.
        self.access = WorldAccessSchema(self.world, self.enclave)
        payload = self.access.reset(
            seed=seed,
            auditory_cue=f"Loaded Level {level} ({track} track) inside enclave.",
        )
        return self._snapshot(payload, last_reward=0.0, audit=None)

    def step(self, action: str) -> dict[str, Any]:
        if action not in _ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self.done:
            raise RuntimeError("Episode complete. Click Reset or New Seed to continue.")
        payload, reward, done, audit = self.access.execute_decision_step(
            proposed_action=action,  # type: ignore[arg-type]
        )
        self.total_reward += reward
        self.done = done
        return self._snapshot(payload, last_reward=reward, audit=asdict(audit))

    def _snapshot(self, payload: Any, last_reward: float, audit: dict[str, Any] | None) -> dict[str, Any]:
        tier = (
            "Foundation"
            if self.level <= 15
            else "Intermediate"
            if self.level <= 40
            else f"Specialization / {stage_for_level(self.level)}"
        )
        return {
            "level": self.level,
            "tier": tier,
            "track": self.track,
            "seed": self.seed,
            "step": self.access.step_count,
            "done": self.done,
            "last_reward": round(last_reward, 4),
            "total_reward": round(self.total_reward, 4),
            "image": _rgb_to_png_data_url(payload.visual_pixels, payload.width, payload.height),
            "task": payload.task_goal,
            "auditory_cue": payload.auditory_cue,
            "touch_feedback": payload.touch_feedback,
            "governed_feedback": payload.governed_feedback,
            "audit": audit,
            "telemetry": self.enclave.get_telemetry(),
            "container": {
                "state": self.enclave.state.value,
                "certified_level": self.enclave.certified_level,
                "export_allowed": self.enclave.state.value == "PROMOTED_LEVEL_11_3D",
                "bounds_min": list(self.enclave.boundary_guard.min_bounds),
                "bounds_max": list(self.enclave.boundary_guard.max_bounds),
                "checkpoint_exists": Path("checkpoints/best_model.pt").exists(),
                "export_package_exists": Path("exported_model/manifest.json").exists(),
                "containment": get_containment_capabilities(),
            },
        }


session = SessionState()


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: int = 1
    track: str = "agentic"
    seed: int = 42


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str


class CertifyRequest(BaseModel):
    """Requires a server-owned artifact_id; arbitrary client paths and raw scores are rejected."""
    model_config = ConfigDict(extra="forbid")
    artifact_id: str
    expected_level: int = 10


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    return {
        "total_levels": 100,
        "actions": sorted(_ACTIONS),
        "tracks": [asdict(t) for t in list_tracks()],
        "containment": get_containment_capabilities(),
        "schemas": [
            {"id": 1, "name": "BoundaryGuardSchema", "role": "2D/3D spatial bounds & neutralization"},
            {"id": 2, "name": "FollowupSupervisorSchema", "role": "Shadow flight recorder & idle telemetry"},
            {"id": 3, "name": "SafetyAuditSchema", "role": "Illegal action & loop exploit defense"},
            {"id": 4, "name": "FastGrowthEvaluatorSchema", "role": "Potential-based shaping & velocity"},
            {"id": 5, "name": "ModularityCausalSchema", "role": "State mutations & dependency graph"},
            {"id": 6, "name": "WorldAccessSchema", "role": "See/Listen/Touch gateway obeying 1-5"},
        ],
    }


@app.post("/api/reset")
def reset_world(req: ResetRequest) -> dict[str, Any]:
    try:
        return session.reset(
            level=req.level,
            track=req.track,
            seed=req.seed,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/api/step")
def step_world(req: StepRequest) -> dict[str, Any]:
    try:
        return session.step(req.action)
    except (ValueError, RuntimeError) as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/api/certify")
def certify_level(req: CertifyRequest) -> dict[str, Any]:
    try:
        manifest_path = registry.resolve_and_verify(req.artifact_id)
        ind_report = independently_verify_experiment(manifest_path)
        if not ind_report.passed:
            raise HTTPException(
                status_code=403,
                detail=f"Independent verification failed ({ind_report.status}): {'; '.join(ind_report.reasons)}",
            )
        passed = session.enclave.certify_from_manifest(
            manifest_path=manifest_path,
            expected_level=req.expected_level,
            threshold=0.80,
            min_eval_episodes=20,
        )
    except HTTPException:
        raise
    except (RegistrySecurityError, ManifestVerificationError, PermissionError, ValueError) as err:
        raise HTTPException(status_code=403, detail=str(err)) from err

    return {
        "passed": passed,
        "enclave_state": session.enclave.state.value,
        "certified_level": session.enclave.certified_level,
        "export_allowed": session.enclave.state.value == "PROMOTED_LEVEL_11_3D",
        "bounds_max": list(session.enclave.boundary_guard.max_bounds),
    }


@app.post("/api/export-check")
def export_check() -> dict[str, Any]:
    try:
        session.enclave.export_model_check()
        return {"allowed": True, "message": "Export permitted: Level 10 mastery certified."}
    except PermissionError as err:
        return {"allowed": False, "message": str(err)}
