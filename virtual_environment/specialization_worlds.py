"""Multi-path Specialization Tier (Levels 41-100) for different model goals.

Reuses SocialDialogueWorld + SocialWorldSpec with zero duplicated rendering
code. Users pick a specialization track ('agentic', 'generative', 'automation')
and each track dynamically generates its 60 curriculum levels across 5 stages:
  L41-L55: Schooling     (domain prerequisites)
  L56-L70: College       (multi-step tools & constraints)
  L71-L85: University    (novel combinations & reasoning)
  L86-L95: Simulated Work (role-specific tasks with colleagues/clients)
  L96-L100: Capstone     (integrated final evaluation before export)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .intermediate_worlds import SocialDialogueWorld, SocialWorldSpec
from .npc_world import DialogueProvider


TrackName = Literal["agentic", "generative", "automation"]


@dataclass(frozen=True)
class SpecializationTrack:
    track_id: TrackName
    title: str
    description: str
    npc_roles: tuple[str, ...]
    stage_focus: dict[str, tuple[str, ...]]


TRACKS: dict[TrackName, SpecializationTrack] = {
    "agentic": SpecializationTrack(
        track_id="agentic",
        title="Agentic & Tool-Use Model",
        description="Planning, tool selection, verification, error recovery, and autonomous task execution.",
        npc_roles=("planner", "reviewer", "client"),
        stage_focus={
            "Schooling": ("Goal Parsing", "Action Ordering", "Checklists"),
            "College": ("Tool Chaining", "State Checks", "Budget Limits"),
            "University": ("Novel Workflows", "Fault Recovery", "Tradeoff Analysis"),
            "Simulated Work": ("Ticket Triage", "Multi-Team Handoff", "SLA Delivery"),
            "Capstone": ("End-to-End Autonomous Project",),
        },
    ),
    "generative": SpecializationTrack(
        track_id="generative",
        title="Generative & Creative Model",
        description="Coherent drafting, audience adaptation, critique-revision loops, and structured creation.",
        npc_roles=("editor", "audience", "critic"),
        stage_focus={
            "Schooling": ("Topic Framing", "Tone Matching", "Clarity"),
            "College": ("Structured Outlines", "Revision Loops", "Style Control"),
            "University": ("Cross-Domain Synthesis", "Constraint Creativity", "Fact Checking"),
            "Simulated Work": ("Client Brief", "Editorial Review", "Final Publish"),
            "Capstone": ("Integrated Creative Portfolio",),
        },
    ),
    "automation": SpecializationTrack(
        track_id="automation",
        title="Automation & Operations Model",
        description="Rule pipelines, anomaly handling, scheduling, QA gates, and safe operational execution.",
        npc_roles=("operator", "auditor", "scheduler"),
        stage_focus={
            "Schooling": ("Trigger Rules", "Input Validation", "Status Logging"),
            "College": ("Pipeline Routing", "Retry Policies", "Threshold Alerts"),
            "University": ("Anomaly Triage", "Escalation Logic", "Load Balancing"),
            "Simulated Work": ("Shift Handover", "Incident Response", "Compliance Audit"),
            "Capstone": ("Autonomous Operations Runbook",),
        },
    ),
}


def list_tracks() -> list[SpecializationTrack]:
    """Returns all available specialization paths for Levels 41-100."""
    return list(TRACKS.values())


def stage_for_level(level: int) -> str:
    if not (41 <= level <= 100):
        raise ValueError(f"Level {level} is outside specialization tier (41-100).")
    if level <= 55:
        return "Schooling"
    if level <= 70:
        return "College"
    if level <= 85:
        return "University"
    if level <= 95:
        return "Simulated Work"
    return "Capstone"


def build_specialization_spec(level: int, track: TrackName = "agentic") -> SocialWorldSpec:
    """Builds a deterministic SocialWorldSpec for any level (41-100) and track."""
    if track not in TRACKS:
        raise ValueError(f"Unknown track '{track}'. Choose from: {sorted(TRACKS)}.")
    stage = stage_for_level(level)
    cfg = TRACKS[track]
    focus_items = cfg.stage_focus[stage]
    focus = focus_items[(level - 41) % len(focus_items)]

    if stage == "Schooling":
        npcs = cfg.npc_roles[:1]
        distractors, has_wall, requires_switch = 1, False, False
    elif stage == "College":
        npcs = cfg.npc_roles[:2]
        distractors, has_wall, requires_switch = 2, True, False
    elif stage == "University":
        npcs = cfg.npc_roles[:2]
        distractors, has_wall, requires_switch = 2, True, True
    elif stage == "Simulated Work":
        npcs = cfg.npc_roles
        distractors, has_wall, requires_switch = 3, True, True
    else:
        npcs = cfg.npc_roles
        distractors, has_wall, requires_switch = 3, True, True

    return SocialWorldSpec(
        level=level,
        name=f"{stage}: {focus} ({track})",
        category=f"{cfg.title} / {stage}",
        npc_roles=npcs,
        distractors=distractors,
        has_wall=has_wall,
        requires_switch=requires_switch,
        requires_clue=True,
        clue_text=f"Verified {track} step for {focus.lower()}.",
    )


def make_specialization_world(
    level: int,
    track: TrackName = "agentic",
    provider: DialogueProvider | None = None,
) -> SocialDialogueWorld:
    """Instantiates a Levels 41-100 world for the selected specialization track."""
    spec = build_specialization_spec(level=level, track=track)
    return SocialDialogueWorld(spec=spec, provider=provider, max_steps=100)
