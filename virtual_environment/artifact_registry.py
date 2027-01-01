"""Server-owned artifact registry and HMAC-signed manifest provenance (Correction C).

Prevents untrusted clients from passing arbitrary filesystem paths or forged
manifests with matching hashes. Artifacts are resolved strictly by safe ID
inside a controlled registry directory, with traversal and symlink-escape checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import re
from typing import Any


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class RegistrySecurityError(PermissionError):
    """Raised on path traversal, symlink escape, unknown artifact ID, or bad signature."""


@dataclass(frozen=True)
class RegisteredArtifact:
    artifact_id: str
    manifest_path: Path
    experiment_id: str
    branch_id: str
    signature: str


class ArtifactRegistry:
    """Controlled local registry resolving manifest IDs without arbitrary paths."""

    def __init__(self, root_dir: str | Path, signing_secret: str) -> None:
        if not signing_secret or len(signing_secret) < 16:
            raise ValueError("signing_secret must be at least 16 characters.")
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._secret = signing_secret.encode("utf-8")

    def _validate_id(self, artifact_id: str) -> str:
        if not isinstance(artifact_id, str) or not _SAFE_ID_RE.match(artifact_id):
            raise RegistrySecurityError(f"Invalid artifact_id: '{artifact_id}'.")
        if ".." in artifact_id:
            raise RegistrySecurityError(f"Path traversal blocked in artifact_id: '{artifact_id}'.")
        return artifact_id

    def _manifest_file(self, artifact_id: str) -> Path:
        safe_id = self._validate_id(artifact_id)
        candidate = (self.root_dir / f"{safe_id}.manifest.json")
        if candidate.is_symlink():
            raise RegistrySecurityError(f"Symlink escape blocked for artifact_id '{safe_id}'.")
        resolved = candidate.resolve()
        if resolved.parent != self.root_dir:
            raise RegistrySecurityError(f"Artifact path escaped registry root: '{safe_id}'.")
        return resolved

    def sign_payload(self, manifest: dict[str, Any]) -> str:
        """Computes server-controlled HMAC-SHA256 bound to identity & integrity digests."""
        binding = {
            "experiment_id": manifest.get("experiment_id", ""),
            "branch_id": manifest.get("branch_id", ""),
            "checkpoint_sha256": manifest.get("checkpoint_sha256", ""),
            "trace_sha256": manifest.get("trace_sha256", ""),
            "config_digest": manifest.get("config_digest", ""),
        }
        canonical = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()

    def register_manifest(self, artifact_id: str, manifest_path: str | Path) -> RegisteredArtifact:
        """Copies a verified experiment manifest into the registry and signs it."""
        src = Path(manifest_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Manifest not found: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        signature = self.sign_payload(data)
        data["server_signature"] = signature
        target = self._manifest_file(artifact_id)
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return RegisteredArtifact(
            artifact_id=artifact_id,
            manifest_path=target,
            experiment_id=str(data.get("experiment_id", "")),
            branch_id=str(data.get("branch_id", "")),
            signature=signature,
        )

    def resolve_and_verify(self, artifact_id: str) -> Path:
        """Resolves an artifact_id inside root_dir and verifies its HMAC signature."""
        target = self._manifest_file(artifact_id)
        if not target.is_file():
            raise RegistrySecurityError(f"Unknown artifact_id: '{artifact_id}'.")
        data = json.loads(target.read_text(encoding="utf-8"))
        claimed_sig = data.get("server_signature")
        if not isinstance(claimed_sig, str) or not claimed_sig:
            raise RegistrySecurityError(f"Manifest '{artifact_id}' is missing server_signature.")
        expected_sig = self.sign_payload(data)
        if not hmac.compare_digest(claimed_sig, expected_sig):
            raise RegistrySecurityError(f"Manifest '{artifact_id}' signature verification failed.")
        return target
