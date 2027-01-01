"""Online interaction-based reinforcement learning trainer for SensorimotorWorld."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
import uuid

import torch

from .action_router import (
    ActionRouter,
    TraceLogger,
    factorial_arm_name,
    make_factorial_router,
)
from .baselines import ScriptedVisualPolicy
from .certification import compute_file_sha256
from .curriculum import CurriculumController
from .goals import GOAL_SCHEMA_VERSION
from .learner import Learner
from .world import ACTION_SCHEMA_VERSION, OBSERVATION_SCHEMA_VERSION, SensorimotorWorld


def make_world_for_level(level: int, track: str = "agentic"):
    """Instantiates the simulation world corresponding to curriculum level."""
    if level == 1:
        return SensorimotorWorld()
    elif level == 2:
        from .symbols_world import SymbolWorld
        return SymbolWorld()
    elif level == 3:
        from .word_formation_world import WordWorld
        return WordWorld()
    else:
        from .foundation_worlds import FOUNDATION_WORLD_CLASSES
        world_cls = FOUNDATION_WORLD_CLASSES.get(level)
        if world_cls is not None:
            return world_cls()
        if 16 <= level <= 40:
            from .intermediate_worlds import make_intermediate_world
            return make_intermediate_world(level)
        if 41 <= level <= 100:
            from .specialization_worlds import make_specialization_world
            return make_specialization_world(level, track=track)  # type: ignore[arg-type]
        raise ValueError(f"Level {level} environment is not yet implemented.")


@dataclass
class TrainingMetrics:
    episode: int
    total_steps: int
    train_reward: float
    train_success: bool
    rolling_success_rate: float
    loss: float
    policy_loss: float
    value_loss: float
    eval_success_rate: float | None
    eval_mean_steps: float | None
    elapsed_seconds: float


@dataclass
class RunManifest:
    learner_name: str
    goal_conditioned: bool
    goal_schema_version: str
    observation_schema_version: str
    action_schema_version: str
    initialization_seed: int
    total_episodes: int
    total_steps: int
    train_seeds_range: tuple[int, int]
    validation_seeds_range: tuple[int, int]
    eval_seeds_range: tuple[int, int]
    hardware: str
    python_version: str
    final_train_success_rate: float
    final_eval_success_rate: float
    checkpoint_path: str
    history: list[dict[str, Any]]
    level: int = 1
    model_config: dict[str, Any] = None  # type: ignore[assignment]
    checkpoint_sha256: str = ""
    action_mode: str = "unguided"
    eval_mode: str = "unguided"
    trace_path: str | None = None
    trace_sha256: str | None = None
    monitoring_evidence: dict[str, Any] | None = None
    eval_evidence: dict[str, Any] | None = None
    # Provenance & 2x2 factorial fields (Corrections A, B, C)
    experiment_id: str = ""
    branch_id: str = "branch_0"
    factorial_arm: str = "baseline"
    enable_governance: bool = False
    enable_shaping: bool = False
    source_commit: str = "unknown"
    config_digest: str = ""
    created_at_utc: str = ""


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class WorldTrainer:
    """Orchestrates interaction-generated training of the from-scratch neural learner."""

    def __init__(
        self,
        level: int = 1,
        learner: Learner | None = None,
        world: Any | None = None,
        checkpoint_dir: str | Path = "checkpoints",
        learning_rate: float = 5e-4,
        gamma: float = 0.95,
        load_existing_checkpoint: bool = False,
        goal_conditioned: bool = False,
        initialization_seed: int = 0,
        governed: bool = False,
        enable_governance: bool | None = None,
        enable_shaping: bool | None = None,
        experiment_id: str | None = None,
        branch_id: str = "branch_0",
        router: ActionRouter | None = None,
        record_trace: bool = True,
    ) -> None:
        self.level = level
        self.world = world or make_world_for_level(level)
        self.record_trace = record_trace
        self.experiment_id = experiment_id or f"exp_{uuid.uuid4().hex[:12]}"
        self.branch_id = branch_id
        self.initialization_seed = initialization_seed

        if router is not None:
            self.router: ActionRouter = router
            self.enable_governance = router.enable_governance
            self.enable_shaping = router.enable_shaping
        else:
            gov_flag = governed if enable_governance is None else enable_governance
            shp_flag = governed if enable_shaping is None else enable_shaping
            self.enable_governance = gov_flag
            self.enable_shaping = shp_flag
            self.router = make_factorial_router(
                world=self.world,
                enable_governance=gov_flag,
                enable_shaping=shp_flag,
                experiment_id=self.experiment_id,
                branch_id=self.branch_id,
                init_seed=initialization_seed,
            )
        self.governed = self.enable_governance
        self.goal_conditioned = goal_conditioned
        if goal_conditioned and level == 3:
            raise ValueError(
                "Goal schema v1 supports Levels 1-2 only; define an observable "
                "sequence-progress goal before conditioning Level 3."
            )
        if learner is None:
            torch.manual_seed(initialization_seed)
            self.learner = Learner(
                learning_rate=learning_rate,
                gamma=gamma,
                goal_conditioned=goal_conditioned,
            )
        else:
            if learner.goal_conditioned != goal_conditioned:
                raise ValueError(
                    "Trainer and learner goal-conditioning settings must match."
                )
            self.learner = learner
        self.checkpoint_dir = Path(checkpoint_dir).expanduser()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if load_existing_checkpoint:
            best_ckpt = self.checkpoint_dir / "best_model.pt"
            if best_ckpt.exists():
                self.learner.load_checkpoint(best_ckpt)

    def train(
        self,
        episodes: int = 100,
        eval_interval: int = 20,
        eval_episodes: int = 10,
        train_seed_start: int = 100,
        eval_seed_start: int = 1000,
        test_seed_start: int | None = None,
        verbose: bool = True,
        record_curriculum: bool = True,
        batch_episodes: int = 1,
    ) -> RunManifest:
        """Trains the learner from scratch via interaction on procedural world seeds."""
        if episodes <= 0 or eval_interval <= 0 or eval_episodes <= 0:
            raise ValueError("Episodes, evaluation interval, and evaluation episodes must be positive.")
        if batch_episodes <= 0:
            raise ValueError("batch_episodes must be positive.")
        if train_seed_start < 0 or eval_seed_start < 0:
            raise ValueError("Training and validation seeds must be non-negative.")
        if test_seed_start is None:
            test_seed_start = eval_seed_start + eval_episodes
        if test_seed_start < 0:
            raise ValueError("Test seed start must be non-negative.")
        train_seeds = set(range(train_seed_start + 1, train_seed_start + episodes + 1))
        validation_seeds = set(range(eval_seed_start, eval_seed_start + eval_episodes))
        test_seeds = set(range(test_seed_start, test_seed_start + eval_episodes))
        if (
            train_seeds & validation_seeds
            or train_seeds & test_seeds
            or validation_seeds & test_seeds
        ):
            raise ValueError("Training, validation, and final test seed ranges must not overlap.")

        history: list[TrainingMetrics] = []
        recent_successes: list[int] = []
        best_eval_rate = -1.0
        start_time = time.perf_counter()
        total_steps = 0
        last_loss_info: dict[str, float] = {
            "total_loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
        }

        best_checkpoint_path = self.checkpoint_dir / "best_model.pt"
        trace_file = self.checkpoint_dir / "interaction_trace.jsonl" if self.record_trace else None
        logger = TraceLogger(trace_file) if trace_file is not None else None

        if verbose:
            print(f"=== Starting Training from Scratch ({episodes} episodes) ===")
            print(f"Mode: {self.router.mode} | Hardware: {platform.processor() or 'CPU'} | Device: {self.learner.device}")
            print(f"Checkpoints: {self.checkpoint_dir.resolve()}\n")

        try:
            for ep in range(1, episodes + 1):
                seed = train_seed_start + ep
                obs = self.router.reset(seed=seed)
                done = False
                ep_reward = 0.0
                success = False

                while not done:
                    action = self.learner.act(obs, record=True, deterministic=False)
                    obs, record = self.router.step(
                        action,
                        episode=ep,
                        seed=seed,
                        phase="train",
                        episode_id=f"train_ep{ep}_s{seed}",
                    )
                    if logger is not None:
                        logger.log(record)
                    self.learner.record_feedback(record.total_reward, record.done)
                    ep_reward += record.total_reward
                    done = record.done
                    success = record.success
                    total_steps += 1
                    if done:
                        break

                recent_successes.append(1 if success else 0)
                if len(recent_successes) > 30:
                    recent_successes.pop(0)
                rolling_rate = sum(recent_successes) / len(recent_successes)

                # Update weights via policy gradient backpropagation
                if ep % batch_episodes == 0 or ep == episodes:
                    loss_info = self.learner.update()
                else:
                    loss_info = last_loss_info

                last_loss_info = loss_info

                eval_rate = None
                eval_steps = None
                # Use validation seeds for checkpoint selection; final test seeds stay untouched.
                if ep % eval_interval == 0 or ep == episodes:
                    eval_rate, eval_steps = self.evaluate(
                        num_episodes=eval_episodes, seed_start=eval_seed_start
                    )
                    if eval_rate > best_eval_rate:
                        best_eval_rate = eval_rate
                        self.learner.save_checkpoint(
                            best_checkpoint_path,
                            metadata={
                                "episode": ep,
                                "eval_success_rate": eval_rate,
                                "eval_mean_steps": eval_steps,
                            },
                        )

                metric = TrainingMetrics(
                    episode=ep,
                    total_steps=total_steps,
                    train_reward=ep_reward,
                    train_success=success,
                    rolling_success_rate=rolling_rate,
                    loss=loss_info.get("total_loss", 0.0),
                    policy_loss=loss_info.get("policy_loss", 0.0),
                    value_loss=loss_info.get("value_loss", 0.0),
                    eval_success_rate=eval_rate,
                    eval_mean_steps=eval_steps,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
                history.append(metric)

                if verbose and (ep % eval_interval == 0 or ep == episodes or ep == 1):
                    eval_str = f"| Validation: {eval_rate:.1%}" if eval_rate is not None else ""
                    print(
                        f"Ep {ep:3d}/{episodes} | Steps: {total_steps:5d} | "
                        f"Rolling Train: {rolling_rate:.1%} | Loss: {metric.loss:.4f} {eval_str}"
                    )
        finally:
            if logger is not None:
                logger.close()

        evidence = self.router.get_evidence()

        final_checkpoint_path = self.checkpoint_dir / "final_model.pt"
        self.learner.save_checkpoint(
            final_checkpoint_path,
            metadata={"total_episodes": episodes, "total_steps": total_steps},
        )

        self.learner.load_checkpoint(best_checkpoint_path)
        test_logger = None
        if trace_file is not None:
            test_logger = trace_file.open("a", encoding="utf-8")
        try:
            final_eval_rate, _ = self.evaluate(
                num_episodes=eval_episodes,
                seed_start=test_seed_start,
                phase="test",
                trace_handle=test_logger,
            )
        finally:
            if test_logger is not None:
                test_logger.close()
        eval_evidence = self.last_eval_evidence

        checkpoint_sha256 = compute_file_sha256(best_checkpoint_path)
        trace_sha256 = (
            compute_file_sha256(trace_file)
            if trace_file is not None and trace_file.is_file()
            else None
        )
        model_config = {
            "network_class": self.learner.network.__class__.__name__,
            "num_parameters": sum(p.numel() for p in self.learner.network.parameters()),
            "goal_conditioned": self.goal_conditioned,
            "gamma": self.learner.gamma,
            "value_coef": self.learner.value_coef,
            "entropy_coef": self.learner.entropy_coef,
            "gae_lambda": self.learner.gae_lambda,
            "clip_epsilon": self.learner.clip_epsilon,
            "ppo_epochs": self.learner.ppo_epochs,
            "minibatch_size": self.learner.minibatch_size,
            "target_kl": self.learner.target_kl,
        }
        arm_name = factorial_arm_name(self.enable_governance, self.enable_shaping)
        cfg_canonical = json.dumps(
            {
                "level": self.level,
                "initialization_seed": self.initialization_seed,
                "episodes": episodes,
                "enable_governance": self.enable_governance,
                "enable_shaping": self.enable_shaping,
                "model_config": model_config,
                "train_seeds_range": [train_seed_start + 1, train_seed_start + episodes],
                "validation_seeds_range": [eval_seed_start, eval_seed_start + eval_episodes - 1],
                "eval_seeds_range": [test_seed_start, test_seed_start + eval_episodes - 1],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        config_digest = hashlib.sha256(cfg_canonical).hexdigest()

        manifest = RunManifest(
            learner_name=self.learner.name,
            goal_conditioned=self.goal_conditioned,
            goal_schema_version=GOAL_SCHEMA_VERSION,
            observation_schema_version=OBSERVATION_SCHEMA_VERSION,
            action_schema_version=ACTION_SCHEMA_VERSION,
            initialization_seed=self.initialization_seed,
            total_episodes=episodes,
            total_steps=total_steps,
            train_seeds_range=(train_seed_start + 1, train_seed_start + episodes),
            validation_seeds_range=(
                eval_seed_start,
                eval_seed_start + eval_episodes - 1,
            ),
            eval_seeds_range=(
                test_seed_start,
                test_seed_start + eval_episodes - 1,
            ),
            hardware=f"{platform.system()} {platform.machine()}",
            python_version=platform.python_version(),
            final_train_success_rate=rolling_rate,
            final_eval_success_rate=final_eval_rate,
            checkpoint_path=str(best_checkpoint_path.resolve()),
            history=[asdict(m) for m in history],
            level=self.level,
            model_config=model_config,
            checkpoint_sha256=checkpoint_sha256,
            action_mode=self.router.mode,
            eval_mode=self.router.mode,
            trace_path=str(trace_file.resolve()) if trace_file is not None else None,
            trace_sha256=trace_sha256,
            monitoring_evidence=evidence,
            eval_evidence=eval_evidence,
            experiment_id=self.experiment_id,
            branch_id=self.branch_id,
            factorial_arm=arm_name,
            enable_governance=self.enable_governance,
            enable_shaping=self.enable_shaping,
            source_commit=_git_commit_sha(),
            config_digest=config_digest,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
        )

        manifest_path = self.checkpoint_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
        if verbose:
            print(f"\nTraining Complete. Run manifest saved to: {manifest_path.resolve()}")
            print(f"Final Held-Out Success Rate: {final_eval_rate:.1%}")

        if record_curriculum:
            ctrl = CurriculumController(state_file=self.checkpoint_dir / "curriculum_state.json")
            passed, gate_msg = ctrl.record_evaluation(self.level, final_eval_rate)
            if verbose:
                print(f"[Curriculum Gate] {gate_msg}")

        return manifest

    def _make_eval_router(self) -> ActionRouter:
        """Creates a fresh router matching training governance/shaping flags so
        eval enforces identical conditions without polluting training telemetry."""
        return make_factorial_router(
            world=self.world,
            enable_governance=self.enable_governance,
            enable_shaping=self.enable_shaping,
            experiment_id=self.experiment_id,
            branch_id=self.branch_id,
            init_seed=self.initialization_seed,
        )

    def evaluate(
        self,
        num_episodes: int = 10,
        seed_start: int = 1000,
        phase: str = "validation",
        trace_handle: Any | None = None,
    ) -> tuple[float, float]:
        """Runs deterministic evaluation routed identically to training mode."""
        eval_router = self._make_eval_router()
        successes = 0
        total_steps = 0
        for i in range(num_episodes):
            seed = seed_start + i
            obs = eval_router.reset(seed=seed)
            done = False
            steps = 0
            success = False
            while not done:
                action = self.learner.act(obs, record=False, deterministic=True)
                obs, record = eval_router.step(
                    action,
                    episode=i + 1,
                    seed=seed,
                    phase=phase,
                    episode_id=f"{phase}_ep{i + 1}_s{seed}",
                )
                if trace_handle is not None:
                    trace_handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")
                done = record.done
                success = record.success
                steps += 1
                if done:
                    break
            if success:
                successes += 1
            total_steps += steps

        self.last_eval_evidence = eval_router.get_evidence()
        success_rate = successes / num_episodes if num_episodes else 0.0
        mean_steps = total_steps / num_episodes if num_episodes else 0.0
        return success_rate, mean_steps
