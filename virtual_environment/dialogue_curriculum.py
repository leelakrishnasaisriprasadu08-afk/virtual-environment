"""Templated, deterministic, world-verified dialogues for early curriculum levels.

Uses slot variations (direction, steps, object, color, symbol) with disjoint
train/test splits so a small student model can learn grounded wording offline
on CPU before switching SharedWeightNPCHub to live Ollama NPCs at higher levels.
"""

from __future__ import annotations

from dataclasses import dataclass
import random

from .npc_world import CharacterProfile, DialogueTurn, ScriptedDialogueProvider, SharedWeightNPCHub


_DIRECTIONS = ("north", "east", "south", "west")
_COLORS = ("red", "blue", "green", "yellow")
_OBJECTS = ("block", "key", "door", "button")
_SYMBOLS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class GroundedPromptSample:
    """One slot-varied world-grounded dialogue pair."""

    prompt: str
    response: str
    world_verified_fact: str
    split: str


def generate_grounded_dialogues(
    num_samples: int = 120,
    seed: int = 42,
    split: str = "train",
) -> list[GroundedPromptSample]:
    """Generates deterministic Q/A pairs grounded in simple world facts."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'.")

    rng = random.Random(seed + (10_000 if split == "test" else 0))
    samples: list[GroundedPromptSample] = []

    train_templates = (
        "Where is the {color} {obj}?",
        "How do I reach the {color} {obj}?",
        "Tell me where symbol {sym} is.",
    )
    test_templates = (
        "Guide me to the {color} {obj}.",
        "Which way to the {color} {obj}?",
        "Locate symbol {sym} for me.",
    )
    templates = train_templates if split == "train" else test_templates

    for _ in range(num_samples):
        direction = rng.choice(_DIRECTIONS)
        steps = rng.randint(1, 5)
        color = rng.choice(_COLORS)
        obj = rng.choice(_OBJECTS)
        sym = rng.choice(_SYMBOLS)
        template = rng.choice(templates)

        if "{sym}" in template:
            prompt = template.format(sym=sym)
            fact = f"symbol {sym} is {steps} steps {direction}."
            response = f"move {steps} {direction} to touch {sym}."
        else:
            prompt = template.format(color=color, obj=obj)
            fact = f"the {color} {obj} is {steps} steps {direction}."
            response = f"move {steps} {direction} to reach {color} {obj}."

        samples.append(
            GroundedPromptSample(
                prompt=prompt,
                response=response,
                world_verified_fact=fact,
                split=split,
            )
        )
    return samples


def populate_hub_from_samples(
    samples: list[GroundedPromptSample],
    model_name: str = "template-v1",
) -> tuple[SharedWeightNPCHub, list[DialogueTurn]]:
    """Logs templated grounded dialogues through SharedWeightNPCHub for JSONL export."""
    replies = [s.response for s in samples]
    provider = ScriptedDialogueProvider(responses={"Guide": replies})
    hub = SharedWeightNPCHub(provider)
    hub.register(
        CharacterProfile(
            character_id="guide",
            name="Guide",
            role="teacher",
            persona="Give short, exact grounded directions.",
            model_name=model_name,
        )
    )
    turns: list[DialogueTurn] = []
    for sample in samples:
        turns.append(
            hub.speak(
                speaker_id="guide",
                prompt=sample.prompt,
                world_verified_fact=sample.world_verified_fact,
            )
        )
    return hub, turns
