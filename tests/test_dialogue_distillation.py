from pathlib import Path
import tempfile
import unittest

from virtual_environment.dialogue_curriculum import (
    generate_grounded_dialogues,
    populate_hub_from_samples,
)
from virtual_environment.language_student import (
    generate_student_reply,
    train_student_from_jsonl,
)


class DialogueDistillationPipelineTests(unittest.TestCase):
    def test_end_to_end_templated_dialogue_distillation_learns_on_cpu(self) -> None:
        train_samples = generate_grounded_dialogues(num_samples=60, seed=1, split="train")
        test_samples = generate_grounded_dialogues(num_samples=10, seed=2, split="test")

        hub, turns = populate_hub_from_samples(train_samples)
        self.assertEqual(len(turns), 60)

        with tempfile.TemporaryDirectory() as tmp_dir:
            jsonl_path = Path(tmp_dir) / "train.jsonl"
            hub.export_distillation_jsonl(jsonl_path)

            model, vocab, report = train_student_from_jsonl(
                jsonl_path,
                epochs=40,
                learning_rate=2e-2,
                seed=7,
            )

            self.assertEqual(report.num_train_records, 60)
            self.assertLess(report.final_loss, report.initial_loss * 0.25)

            # Check response on an unseen test phrasing
            sample = test_samples[0]
            reply = generate_student_reply(
                model, vocab, sample.world_verified_fact, sample.prompt
            )
            self.assertTrue(len(reply) > 0)
            self.assertTrue(reply.startswith("move"))


if __name__ == "__main__":
    unittest.main()
