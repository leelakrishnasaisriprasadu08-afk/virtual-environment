"""Command-line interface for the text-only learning environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .baselines import RandomPolicy, ScriptedVisualPolicy, benchmark_policy
from .ablation import run_goal_conditioning_ablation
from .curriculum import CurriculumController
from .environment import LearningEnvironment
from .evaluator import ResearchEvaluator
from .export import export_model_package
from .memory import StudentMemory, validate_profile_id
from .models import build_model
from .scenes import SCENES
from .trainer import WorldTrainer
from .training import (
    approve_dataset,
    get_run,
    list_models,
    list_runs,
    predict,
    promote_run,
    review_dataset,
    run_events,
    train_dataset,
)


def default_database_path() -> Path:
    configured = os.environ.get("VIRTUAL_ENV_DATA")
    if configured:
        return Path(configured).expanduser()
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return data_home / "virtual-environment" / "student.sqlite3"


def default_training_workspace() -> Path:
    state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return state_home / "virtual-environment" / "training"


def _print_progress(memory: StudentMemory, profile_id: str) -> None:
    rows = memory.progress(profile_id)
    if not rows:
        print("No practice recorded yet.")
    else:
        print("\nProgress")
        for row in rows:
            status = "passed" if row["passed"] else "in progress"
            print(f"- {row['scene_id']}: {status}, {row['attempts']} attempt(s), average {row['average_score']:.2f}")
    preferences = memory.preferences(profile_id)
    if preferences:
        print("\nStored preferences (local to this profile)")
        for key, value in preferences:
            print(f"- {key}: {value}")


def _practice(environment: LearningEnvironment, memory: StudentMemory, profile_id: str, scene_id: str, share_memory: bool) -> None:
    result = environment.practice(profile_id, scene_id, share_memory)
    print(f"\nScene: {result.scene.topic}")
    print(f"Student: {result.response}")
    print(f"Score: {result.score:.0%} | {'PASS' if result.passed else 'RETRY'}")
    print(result.feedback)
    if result.passed and result.scene.preference_candidate:
        key, value = result.scene.preference_candidate
        confirmation = input(f"Save the observed preference '{value}' to profile '{profile_id}'? [y/N] ").strip().casefold()
        if confirmation == "y":
            memory.set_preference(profile_id, key, value)
            print("Preference saved locally.")


def _menu(environment: LearningEnvironment, memory: StudentMemory, profile_id: str, share_memory: bool) -> None:
    while True:
        print("\n1. Practice next scene")
        print("2. Choose a scene")
        print("3. Add or update a profile preference")
        print("4. View progress and preferences")
        print("5. Delete this profile's data")
        print("6. Quit")
        choice = input("Select: ").strip()

        if choice == "1":
            rows = {row["scene_id"]: row["passed"] for row in memory.progress(profile_id)}
            scene = next((item for item in SCENES if not rows.get(item.scene_id, False)), SCENES[0])
            _practice(environment, memory, profile_id, scene.scene_id, share_memory)
        elif choice == "2":
            for index, scene in enumerate(SCENES, 1):
                print(f"{index}. {scene.topic} ({scene.scene_id})")
            selected = input("Scene number: ").strip()
            if selected.isdigit() and 1 <= int(selected) <= len(SCENES):
                scene = SCENES[int(selected) - 1]
                _practice(environment, memory, profile_id, scene.scene_id, share_memory)
            else:
                print("Choose one of the listed scene numbers.")
        elif choice == "3":
            key = input("Preference key: ").strip()
            value = input("Preference value: ").strip()
            try:
                memory.set_preference(profile_id, key, value)
                print("Preference saved locally.")
            except ValueError as error:
                print(error)
        elif choice == "4":
            _print_progress(memory, profile_id)
        elif choice == "5":
            print("This permanently removes this profile's local preferences and practice history.")
            if input(f"Type DELETE to confirm for profile '{profile_id}': ").strip() == "DELETE":
                attempts, preferences = memory.delete_profile(profile_id)
                print(f"Deleted {attempts} practice record(s) and {preferences} preference(s).")
            else:
                print("Deletion cancelled.")
        elif choice == "6":
            return
        else:
            print("Choose a number from 1 to 6.")


def _add_workspace_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", type=Path, default=default_training_workspace())


def _render_ascii_world(world: Any, step: int, action: str | None, reward: float) -> str:
    agent_pos = getattr(world, "_agent_position", (0, 0))
    orientation = getattr(world, "_orientation", 0)
    arrows = ["▲", "►", "▼", "◄"]
    agent_glyph = f"[{arrows[orientation]}]"

    obj_map: dict[tuple[int, int], str] = {}
    if hasattr(world, "_symbol_positions"):
        for sym, pos in world._symbol_positions.items():
            obj_map[pos] = f"[{sym}]"
    elif hasattr(world, "_target_position"):
        sym = getattr(world, "_requested_symbol", "T")
        obj_map[world._target_position] = f"[{sym}]"
        if hasattr(world, "_distractor_position"):
            dist_sym = getattr(world, "_distractor_symbol", "X")
            obj_map[world._distractor_position] = f"[{dist_sym}]"

    lines = []
    lines.append(f"\n╔{'═' * 36}╗")
    lines.append(f"║ Step: {step:2d}/64 | Act: {str(action):12s} | Rew: {reward:+.1f} ║")
    lines.append(f"╠{'═' * 36}╣")
    for y in range(8):
        row = "║ "
        for x in range(8):
            if (x, y) == agent_pos:
                row += f"{agent_glyph} "
            elif (x, y) in obj_map:
                row += f"{obj_map[(x, y)]} "
            else:
                row += " ·  "
        row += "║"
        lines.append(row)
    lines.append(f"╚{'═' * 36}╝")
    return "\n".join(lines)


def _watch_agent(
    level: int = 1,
    policy_type: str = "scripted",
    checkpoint_path: Path | None = None,
    seed: int = 42,
    delay: float = 0.15,
) -> None:
    import time
    from .trainer import make_world_for_level

    world = make_world_for_level(level)
    obs = world.reset(seed=seed)

    if policy_type == "scripted":
        policy = ScriptedVisualPolicy()
    elif policy_type == "random":
        policy = RandomPolicy(seed=seed)
    elif policy_type == "neural":
        from .learner import Learner
        import torch

        checkpoint_config = {}
        if checkpoint_path and Path(checkpoint_path).exists():
            saved_checkpoint = torch.load(checkpoint_path, map_location="cpu")
            checkpoint_config = saved_checkpoint.get("policy_config", {})
        policy = Learner(
            device="cpu",
            goal_conditioned=bool(checkpoint_config.get("goal_conditioned", False)),
        )
        if checkpoint_path and Path(checkpoint_path).exists():
            policy.load_checkpoint(checkpoint_path)
            print(f"Loaded neural checkpoint: {checkpoint_path}")
        else:
            print("Using untrained random neural policy (from scratch).")
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")

    print(f"\n=======================================================")
    print(f"   LIVE AGENT DEMONSTRATION (Level {level})")
    print(f"   Policy: {policy_type.upper()} | Seed: {seed}")
    print(f"   Task:   \"{obs.task}\"")
    print(f"=======================================================")
    print(_render_ascii_world(world, 0, "RESET", 0.0))
    time.sleep(delay)

    done = False
    step = 0
    total_reward = 0.0
    while not done and step < 64:
        if policy_type == "neural":
            action = policy.act(obs, deterministic=True)
        else:
            action = policy.act(obs)
        obs, reward, done, info = world.step(action)
        step += 1
        total_reward += reward
        print(_render_ascii_world(world, step, action, reward))
        time.sleep(delay)

    outcome = "SUCCESS (+1.0)" if total_reward > 0 else ("TIMEOUT" if step >= 64 else "TERMINATED")
    print(f"\n[Episode Finished] Outcome: {outcome} | Total Steps: {step} | Total Reward: {total_reward:+.2f}\n")


def _launch_live_lab() -> None:
    import webbrowser
    html_file = Path("virtual_world_simulator.html").resolve()
    if not html_file.exists():
        html_file = Path(__file__).resolve().parent.parent / "virtual_world_simulator.html"
    print(f"\n[Launching Live Visual Simulator]")
    print(f"File URI: {html_file.as_uri()}")
    print("Opening in default browser. You can inspect the Model's Retina, Live Neural Activations, and Play in Real-Time!\n")
    webbrowser.open(html_file.as_uri())


def _training_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        if args.command == "dataset-review":
            result = review_dataset(args.spec, args.dataset, args.workspace)
        elif args.command == "dataset-approve":
            result = approve_dataset(
                args.review_id,
                args.spec,
                args.dataset,
                args.workspace,
                args.reviewer,
                args.note,
            )
        elif args.command == "train":
            result = train_dataset(args.dataset_version, args.workspace, stream_events=True)
        elif args.command == "promote":
            result = promote_run(args.run_id, args.workspace, args.reviewer, args.note)
        elif args.command == "run-status":
            result = get_run(args.run_id, args.workspace)
            if result is None:
                parser.error(f"No run found with ID '{args.run_id}'.")
        elif args.command == "runs":
            result = list_runs(args.workspace)
        elif args.command == "events":
            result = run_events(args.run_id, args.workspace)
        elif args.command == "models":
            result = list_models(args.workspace)
        elif args.command == "predict":
            result = predict(args.model_id, args.text, args.workspace)
        elif args.command == "train-world":
            trainer = WorldTrainer(
                level=args.level,
                checkpoint_dir=args.checkpoint_dir,
                load_existing_checkpoint=args.continue_training,
                goal_conditioned=args.goal_conditioned,
                initialization_seed=args.seed,
            )
            trainer.train(episodes=args.episodes, eval_interval=args.eval_interval)
            return
        elif args.command == "ablate-goal-conditioning":
            result = run_goal_conditioning_ablation(
                output_dir=args.output_dir,
                episodes=args.episodes,
                eval_interval=args.eval_interval,
                eval_episodes=args.eval_episodes,
                train_seed_start=args.train_seed_start,
                eval_seed_start=args.eval_seed_start,
                test_seed_start=args.test_seed_start,
                initialization_seed=args.seed,
            )
        elif args.command == "benchmark-baselines":
            from .world import SensorimotorWorld
            world = SensorimotorWorld()
            rand_rep = benchmark_policy(RandomPolicy(seed=args.seed), world, range(1, args.episodes + 1))
            script_rep = benchmark_policy(ScriptedVisualPolicy(), world, range(1, args.episodes + 1))
            result = {
                "random_baseline": {
                    "episodes": rand_rep.total_episodes,
                    "success_rate": f"{rand_rep.success_rate:.1%}",
                    "mean_steps": round(rand_rep.mean_steps, 2),
                    "mean_latency_ms": round(rand_rep.mean_step_latency_ms, 2),
                },
                "scripted_baseline": {
                    "episodes": script_rep.total_episodes,
                    "success_rate": f"{script_rep.success_rate:.1%}",
                    "mean_steps": round(script_rep.mean_steps, 2),
                    "mean_latency_ms": round(script_rep.mean_step_latency_ms, 2),
                },
            }
        elif args.command == "evaluate-checkpoint":
            evaluator = ResearchEvaluator()
            report = evaluator.evaluate_checkpoint(
                checkpoint_path=args.checkpoint,
                test_seeds=range(args.seed_start, args.seed_start + args.episodes),
            )
            if args.output_md:
                evaluator.save_markdown_report(report, args.output_md)
            result = {
                "total_test_episodes": report.total_test_episodes,
                "random_baseline": report.random_baseline,
                "scripted_baseline": report.scripted_baseline,
                "learned_agent": report.learned_agent,
                "thesis_conclusion": report.thesis_conclusion,
            }
        elif args.command == "curriculum":
            ctrl = CurriculumController()
            print(ctrl.render_user_dashboard())
            return
        elif args.command == "export":
            result = export_model_package(
                checkpoint_path=args.checkpoint,
                output_dir=args.output_dir,
            )
        elif args.command == "watch-agent":
            _watch_agent(
                level=args.level,
                policy_type=args.policy,
                checkpoint_path=args.checkpoint,
                seed=args.seed,
                delay=args.delay,
            )
            return
        elif args.command == "live-lab":
            _launch_live_lab()
            return
        else:
            parser.error("Unknown command.")
            return
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
        return
    if args.command == "train":
        print(json.dumps(result, sort_keys=True, ensure_ascii=True))
    else:
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Practice language and concepts in a bounded simulated environment.")
    parser.add_argument("--model", choices=("demo", "api"), default=os.environ.get("VIRTUAL_ENV_MODEL", "demo"))
    parser.add_argument("--profile", default="student", help="Local profile ID (letters, numbers, '_' and '-')")
    parser.add_argument("--data", type=Path, default=default_database_path(), help="Local SQLite database path")
    parser.add_argument(
        "--share-memory-with-model",
        action="store_true",
        help="Explicitly allow stored lessons and preferences to be sent to the configured model endpoint",
    )
    commands = parser.add_subparsers(dest="command")

    review_parser = commands.add_parser("dataset-review", help="Validate a JSONL dataset and create a review report")
    review_parser.add_argument("--spec", type=Path, required=True)
    review_parser.add_argument("--dataset", type=Path, required=True)
    _add_workspace_argument(review_parser)

    approval_parser = commands.add_parser("dataset-approve", help="Approve reviewed files and freeze a dataset version")
    approval_parser.add_argument("--review-id", required=True)
    approval_parser.add_argument("--spec", type=Path, required=True)
    approval_parser.add_argument("--dataset", type=Path, required=True)
    approval_parser.add_argument("--reviewer", required=True)
    approval_parser.add_argument("--note", required=True)
    _add_workspace_argument(approval_parser)

    train_parser = commands.add_parser("train", help="Train and evaluate a classifier on an approved dataset version")
    train_parser.add_argument("--dataset-version", required=True)
    _add_workspace_argument(train_parser)

    promote_parser = commands.add_parser("promote", help="Promote a passing candidate after human review")
    promote_parser.add_argument("--run-id", required=True)
    promote_parser.add_argument("--reviewer", required=True)
    promote_parser.add_argument("--note", required=True)
    _add_workspace_argument(promote_parser)

    status_parser = commands.add_parser("run-status", help="Show the status and metrics for one run")
    status_parser.add_argument("--run-id", required=True)
    _add_workspace_argument(status_parser)

    runs_parser = commands.add_parser("runs", help="List training runs")
    _add_workspace_argument(runs_parser)

    events_parser = commands.add_parser("events", help="Show structured events for a run")
    events_parser.add_argument("--run-id", required=True)
    _add_workspace_argument(events_parser)

    models_parser = commands.add_parser("models", help="List approved model versions")
    _add_workspace_argument(models_parser)

    predict_parser = commands.add_parser("predict", help="Run inference with an approved local classifier")
    predict_parser.add_argument("--model-id", required=True)
    predict_parser.add_argument("--text", required=True)
    _add_workspace_argument(predict_parser)

    world_train_parser = commands.add_parser(
        "train-world", help="Train a from-scratch neural policy via interaction in the virtual world"
    )
    world_train_parser.add_argument("--level", type=int, default=1, choices=(1, 2, 3), help="Curriculum level (1: Sensorimotor, 2: Visual Symbols, 3: Word Formation)")
    world_train_parser.add_argument("--episodes", type=int, default=50, help="Number of training episodes")
    world_train_parser.add_argument("--eval-interval", type=int, default=10, help="Evaluate every N episodes")
    world_train_parser.add_argument("--seed", type=int, default=7, help="Model initialization and sampling seed")
    world_train_parser.add_argument(
        "--goal-conditioned",
        action="store_true",
        help="Condition the policy on the current structured goal",
    )
    world_train_parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("checkpoints"), help="Directory to save model checkpoints"
    )
    world_train_parser.add_argument(
        "--continue-training", action="store_true", help="Resume from previous checkpoint in checkpoint-dir"
    )

    ablation_parser = commands.add_parser(
        "ablate-goal-conditioning",
        help="Compare pixels-only and goal-conditioned policies on paired Level 2 seeds",
    )
    ablation_parser.add_argument("--episodes", type=int, default=100)
    ablation_parser.add_argument("--eval-interval", type=int, default=10)
    ablation_parser.add_argument("--eval-episodes", type=int, default=50)
    ablation_parser.add_argument("--train-seed-start", type=int, default=100)
    ablation_parser.add_argument("--eval-seed-start", type=int, default=1000)
    ablation_parser.add_argument(
        "--test-seed-start",
        type=int,
        default=None,
        help="Separate final test seed start (defaults after validation seeds)",
    )
    ablation_parser.add_argument("--seed", type=int, default=7)
    ablation_parser.add_argument(
        "--output-dir", type=Path, default=Path("goal_conditioning_ablation")
    )

    benchmark_parser = commands.add_parser(
        "benchmark-baselines", help="Benchmark random and scripted visual baselines in the virtual world"
    )
    benchmark_parser.add_argument("--episodes", type=int, default=50, help="Number of episodes per policy")
    benchmark_parser.add_argument("--seed", type=int, default=42, help="Random policy seed")

    eval_parser = commands.add_parser(
        "evaluate-checkpoint", help="Evaluate a trained checkpoint against baselines on held-out seeds"
    )
    eval_parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained PyTorch checkpoint (.pt)")
    eval_parser.add_argument("--episodes", type=int, default=50, help="Number of held-out test episodes")
    eval_parser.add_argument("--seed-start", type=int, default=501, help="Starting seed for test distribution")
    eval_parser.add_argument("--output-md", type=Path, default=None, help="Optional output path for markdown report")

    commands.add_parser(
        "curriculum", help="View the human-facing Level 1-15 curriculum progress dashboard"
    )

    export_parser = commands.add_parser(
        "export", help="Package a validated model checkpoint into a portable Docker container distribution"
    )
    export_parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to validated model checkpoint (.pt)"
    )
    export_parser.add_argument(
        "--output-dir", type=Path, default=Path("exported_model"), help="Output directory for packaged artifact"
    )

    watch_parser = commands.add_parser(
        "watch-agent", help="Watch an agent (Scripted, Random, or Trained Neural) navigate the virtual world live in terminal"
    )
    watch_parser.add_argument("--level", type=int, default=1, choices=(1, 2, 3), help="Curriculum level (1, 2, or 3)")
    watch_parser.add_argument("--policy", choices=("scripted", "random", "neural"), default="scripted", help="Policy to demonstrate")
    watch_parser.add_argument("--checkpoint", type=Path, default=None, help="Optional path to neural checkpoint (.pt)")
    watch_parser.add_argument("--seed", type=int, default=42, help="World generation random seed")
    watch_parser.add_argument("--delay", type=float, default=0.15, help="Delay in seconds between steps")

    commands.add_parser(
        "live-lab", help="Launch the interactive real-time Embodied AI Simulator in your default web browser"
    )

    args = parser.parse_args()

    if args.command:
        _training_command(parser, args)
        return

    try:
        profile_id = validate_profile_id(args.profile)
        student = build_model(args.model)
    except ValueError as error:
        parser.error(str(error))

    memory = StudentMemory(args.data)
    try:
        environment = LearningEnvironment(memory, student)
        print("Virtual AI Learning Environment")
        print(f"Model: {student.name} | Profile: {profile_id}")
        print(f"Local memory: {memory.path}")
        if args.model == "demo":
            print("The template baseline runs locally and makes no model API calls.")
        elif args.share_memory_with_model:
            print("Stored lessons and preferences may be sent to the configured model provider.")
        else:
            print("Only the current curated scene is sent to the configured model provider; stored memory stays local.")
        _menu(environment, memory, profile_id, args.share_memory_with_model)
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.")
    except RuntimeError as error:
        print(f"\n{error}")
    finally:
        memory.close()


if __name__ == "__main__":
    main()
