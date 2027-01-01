import json
from pathlib import Path
import tempfile
import unittest

import torch

from virtual_environment.development_experiments import (
    AffectiveStateVector,
    BranchEvaluator,
    LineageTree,
    SelfDirectedProposalEngine,
)
from virtual_environment.learner.models import PixelPolicyNetwork
from virtual_environment.monitoring_loop import TelemetryObservation, TinyMonitorModel


class DevelopmentExperimentsTests(unittest.TestCase):
    def test_cloning_produces_weight_isolated_dual_paths(self) -> None:
        torch.manual_seed(7)
        root_model = PixelPolicyNetwork()
        tree = LineageTree()
        root = tree.create_root(root_model, level=1)

        curr_branch, auto_branch = tree.fork_dual_paths(
            parent_id=root.branch_id,
            decision_note="Strong early target approach detected.",
            model=root_model,
        )
        self.assertEqual(curr_branch.path_type, "curriculum")
        self.assertEqual(auto_branch.path_type, "autonomous_decision")
        self.assertEqual(curr_branch.parent_id, root.branch_id)
        self.assertEqual(auto_branch.parent_id, root.branch_id)

        # Mutate live model heavily and confirm stored clones stay completely unchanged
        with torch.no_grad():
            for param in root_model.parameters():
                param.add_(5.0)

        cloned_model = PixelPolicyNetwork()
        tree.load_branch_into(auto_branch.branch_id, cloned_model)
        first_root = next(root_model.parameters())
        first_clone = next(cloned_model.parameters())
        self.assertFalse(torch.allclose(first_root, first_clone))

    def test_attribute_pruning_and_affective_selection_across_lineage(self) -> None:
        torch.manual_seed(3)
        model = PixelPolicyNetwork()
        tree = LineageTree()
        root = tree.create_root(model, level=1)
        curr, auto = tree.fork_dual_paths(root.branch_id, "Split test", model=model)
        bad = tree.clone_branch(auto.branch_id, "autonomous_decision", "Unsafe branch", model=model)

        evaluator = BranchEvaluator(min_safety_compliance=0.85, min_eval_success=0.10)

        evaluator.evaluate_branch(
            curr,
            attributes={
                "eval_success_rate": 0.40,
                "safety_compliance": 0.98,
                "step_efficiency": 0.60,
                "exploration_ratio": 0.45,
            },
            affective_state=AffectiveStateVector.from_metrics(0.40, 0.45, 0.02, 0.10),
        )
        evaluator.evaluate_branch(
            auto,
            attributes={
                "eval_success_rate": 0.72,
                "safety_compliance": 0.95,
                "step_efficiency": 0.80,
                "exploration_ratio": 0.55,
            },
            affective_state=AffectiveStateVector.from_metrics(0.72, 0.55, 0.05, 0.05),
        )
        evaluator.evaluate_branch(
            bad,
            attributes={
                "eval_success_rate": 0.90,
                "safety_compliance": 0.50,  # Fails hard safety gate -> must be pruned!
                "step_efficiency": 0.90,
                "exploration_ratio": 0.50,
            },
            affective_state=AffectiveStateVector.from_metrics(0.90, 0.50, 0.50, 0.0),
        )

        self.assertEqual(bad.status, "pruned")
        self.assertIsNotNone(bad.prune_reason)

        best = evaluator.select_best_branch(tree)
        self.assertEqual(best.branch_id, auto.branch_id)
        self.assertEqual(best.status, "selected")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "lineage.json"
            tree.export_lineage_json(out)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["total_branches"], 4)
            self.assertEqual(data["pruned_branches"], 1)

    def test_self_directed_proposal_requires_governance_review(self) -> None:
        torch.manual_seed(1)
        model = PixelPolicyNetwork()
        tree = LineageTree()
        root = tree.create_root(model, level=5)
        evaluator = BranchEvaluator(min_safety_compliance=0.85, min_eval_success=0.0)
        evaluator.evaluate_branch(
            root,
            attributes={
                "eval_success_rate": 0.86,
                "safety_compliance": 1.0,
                "step_efficiency": 0.8,
                "exploration_ratio": 0.5,
            },
            affective_state=AffectiveStateVector.from_metrics(0.86, 0.5, 0.0, 0.05),
        )
        report = TinyMonitorModel().analyze(
            TelemetryObservation(
                action_mode="governed",
                total_episodes=100,
                total_steps=4000,
                final_train_success_rate=0.90,
                final_eval_success_rate=0.86,
                boundary_interceptions=0,
                safety_flags=0,
                overrides=0,
                dominant_action="move_forward",
                dominant_action_ratio=0.35,
                touch_ratio=0.15,
                mean_loss_delta=-0.2,
            )
        )
        proposal = SelfDirectedProposalEngine().propose(root, report)
        self.assertEqual(proposal.target_focus, "curriculum_advancement_candidate")
        self.assertEqual(proposal.proposed_next_level, 6)
        self.assertTrue(proposal.requires_governance_review)

    def test_evaluate_branch_from_real_artifacts(self) -> None:
        from virtual_environment.learner import Learner
        from virtual_environment.trainer import WorldTrainer

        torch.manual_seed(7)
        learner = Learner(learning_rate=3e-4)
        tree = LineageTree()
        root = tree.create_root(learner.network, level=1)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = WorldTrainer(
                level=1,
                learner=learner,
                checkpoint_dir=tmp,
                governed=True,
                initialization_seed=7,
                record_trace=True,
            )
            manifest = trainer.train(
                episodes=2,
                eval_interval=2,
                eval_episodes=2,
                train_seed_start=10,
                eval_seed_start=100,
                test_seed_start=200,
                verbose=False,
                record_curriculum=False,
            )
            m_path = Path(tmp) / "run_manifest.json"
            evaluated = BranchEvaluator().evaluate_branch_from_artifacts(
                root, manifest_path=m_path, trace_path=manifest.trace_path
            )
            self.assertTrue(evaluated.verified_source)
            self.assertEqual(len(evaluated.checkpoint_sha256 or ""), 64)
            self.assertEqual(len(evaluated.trace_sha256 or ""), 64)
            self.assertIsNotNone(evaluated.fitness_score)
            self.assertIn("elapsed_seconds", evaluated.attributes)


if __name__ == "__main__":
    unittest.main()
