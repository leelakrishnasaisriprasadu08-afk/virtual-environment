"""Shared-weight multi-character NPC engine and distillation trace logger.

Allows one local Ollama (or compatible) model to serve many distinct characters
simultaneously via per-character personas and isolated conversation memories.
Every generated turn carries provenance metadata (provider, model_name,
network_used) and optional world-verified facts for grounded online distillation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Protocol
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class DialogueProvider(Protocol):
    """Provider-neutral text generation backend for NPC characters."""

    name: str
    uses_network: bool

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 160,
    ) -> str: ...


class ScriptedDialogueProvider:
    """Deterministic, offline provider for reproducible tests and demos."""

    name = "scripted-offline"
    uses_network = False

    def __init__(self, responses: dict[str, list[str]] | None = None) -> None:
        self._responses = responses or {}
        self._cursors: dict[str, int] = {}

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 160,
    ) -> str:
        del temperature, max_tokens
        system_text = messages[0]["content"] if messages else ""
        for key, replies in self._responses.items():
            if key in system_text and replies:
                idx = self._cursors.get(key, 0) % len(replies)
                self._cursors[key] = idx + 1
                return replies[idx]
        last_user = messages[-1]["content"] if messages else ""
        return f"[{model_name}] Noted: {last_user[:120]}"


class OllamaDialogueProvider:
    """Talks to a local (CPU/GPU) or HTTPS remote Ollama server via /api/chat."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
    ) -> None:
        self.base_url, self.uses_network = self._validate_base_url(base_url)
        self.timeout = timeout

    @staticmethod
    def _validate_base_url(base_url: str) -> tuple[str, bool]:
        parsed = urlparse(base_url)
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        if parsed.username or parsed.password or not parsed.hostname:
            raise ValueError("Ollama base URL must not contain embedded credentials.")
        is_local = parsed.hostname in local_hosts
        if parsed.scheme != "https" and not (parsed.scheme == "http" and is_local):
            raise ValueError(
                "Use HTTPS for remote Ollama endpoints; HTTP is allowed only for localhost."
            )
        return base_url.rstrip("/"), (not is_local)

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 160,
    ) -> str:
        if not model_name.strip():
            raise ValueError("model_name must be non-empty.")
        payload = json.dumps(
            {
                "model": model_name.strip(),
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": float(temperature),
                    "num_predict": int(max_tokens),
                },
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read(2_000_000))
            content = data["message"]["content"]
        except (URLError, TimeoutError, OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(
                f"Ollama request failed for model '{model_name}' at {self.base_url}."
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty response.")
        return content.strip()[:4000]


@dataclass
class CharacterProfile:
    """Lightweight state for one NPC powered by a shared model."""

    character_id: str
    name: str
    role: str
    persona: str
    model_name: str
    temperature: float = 0.7
    max_history: int = 12
    history: list[dict[str, str]] = field(default_factory=list)

    def build_messages(
        self,
        prompt: str,
        world_verified_fact: str | None = None,
    ) -> list[dict[str, str]]:
        system_lines = [
            f"You are {self.name} ({self.role}) inside a simulated learning world.",
            self.persona,
            "Keep replies concise, clear, and grounded in the scene.",
            "Do not claim real human consciousness or invent hidden world facts.",
        ]
        if world_verified_fact:
            system_lines.append(f"Verified world fact: {world_verified_fact}")

        messages: list[dict[str, str]] = [
            {"role": "system", "content": "\n".join(system_lines)}
        ]
        if self.max_history > 0:
            messages.extend(self.history[-self.max_history :])
        messages.append({"role": "user", "content": prompt})
        return messages

    def remember(self, prompt: str, response: str) -> None:
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": response})
        if self.max_history > 0 and len(self.history) > self.max_history * 2:
            self.history = self.history[-(self.max_history * 2) :]


@dataclass(frozen=True)
class DialogueTurn:
    """One recorded NPC turn with provenance for grounded student distillation."""

    turn_index: int
    speaker_id: str
    speaker_name: str
    role: str
    provider: str
    model_name: str
    network_used: bool
    prompt: str
    response: str
    world_verified_fact: str | None = None


class SharedWeightNPCHub:
    """Drives multiple distinct NPCs using shared model weights and logs turns."""

    def __init__(self, provider: DialogueProvider) -> None:
        self.provider = provider
        self.characters: dict[str, CharacterProfile] = {}
        self.turns: list[DialogueTurn] = []

    def register(self, character: CharacterProfile) -> None:
        if not character.character_id.strip():
            raise ValueError("character_id must be non-empty.")
        if character.character_id in self.characters:
            raise ValueError(f"Character already registered: {character.character_id}")
        self.characters[character.character_id] = character

    def loaded_models(self) -> list[str]:
        """Unique model names required to serve all registered characters."""
        return sorted({char.model_name for char in self.characters.values()})

    def speak(
        self,
        speaker_id: str,
        prompt: str,
        world_verified_fact: str | None = None,
        max_tokens: int = 160,
    ) -> DialogueTurn:
        if speaker_id not in self.characters:
            raise KeyError(f"Unknown character_id: {speaker_id}")
        char = self.characters[speaker_id]
        messages = char.build_messages(prompt, world_verified_fact=world_verified_fact)
        reply = self.provider.generate(
            model_name=char.model_name,
            messages=messages,
            temperature=char.temperature,
            max_tokens=max_tokens,
        )
        char.remember(prompt, reply)
        turn = DialogueTurn(
            turn_index=len(self.turns),
            speaker_id=char.character_id,
            speaker_name=char.name,
            role=char.role,
            provider=self.provider.name,
            model_name=char.model_name,
            network_used=self.provider.uses_network,
            prompt=prompt,
            response=reply,
            world_verified_fact=world_verified_fact,
        )
        self.turns.append(turn)
        return turn

    def run_dialogue(
        self,
        speaker_ids: list[str],
        topic: str,
        rounds: int = 2,
        world_verified_fact: str | None = None,
        max_tokens: int = 160,
    ) -> list[DialogueTurn]:
        """Runs a turn-by-turn conversation among characters sharing models."""
        if len(speaker_ids) < 2:
            raise ValueError("Provide at least two speakers for a dialogue.")
        if rounds <= 0:
            raise ValueError("rounds must be positive.")

        new_turns: list[DialogueTurn] = []
        last_message = f"Topic: {topic}. Please share your thought concisely."
        for _ in range(rounds):
            for speaker_id in speaker_ids:
                turn = self.speak(
                    speaker_id=speaker_id,
                    prompt=last_message,
                    world_verified_fact=world_verified_fact,
                    max_tokens=max_tokens,
                )
                new_turns.append(turn)
                last_message = f"{turn.speaker_name} ({turn.role}): {turn.response}"
        return new_turns

    def export_distillation_jsonl(self, output_path: str | Path) -> Path:
        """Writes recorded turns as provenance-tagged JSONL for next-token training."""
        target = Path(output_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for turn in self.turns:
                handle.write(json.dumps(asdict(turn), ensure_ascii=True) + "\n")
        return target


def deliver_npc_cue(
    hub: SharedWeightNPCHub,
    speaker_id: str,
    prompt: str,
    world_access: object,
    world_verified_fact: str | None = None,
    max_tokens: int = 160,
) -> tuple[DialogueTurn, object]:
    """Delivers an NPC utterance into WorldAccessSchema as a governed auditory cue."""
    turn = hub.speak(
        speaker_id=speaker_id,
        prompt=prompt,
        world_verified_fact=world_verified_fact,
        max_tokens=max_tokens,
    )
    cue = f"{turn.speaker_name} ({turn.role}): {turn.response}"
    payload = world_access.perceive(auditory_cue=cue)  # type: ignore[attr-defined]
    return turn, payload

