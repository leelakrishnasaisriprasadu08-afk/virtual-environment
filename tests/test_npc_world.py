import json
from pathlib import Path
import tempfile
import unittest

from virtual_environment.npc_world import (
    CharacterProfile,
    OllamaDialogueProvider,
    ScriptedDialogueProvider,
    SharedWeightNPCHub,
)


class SharedWeightNPCHubTests(unittest.TestCase):
    def test_one_model_serves_multiple_characters_with_isolated_memory(self) -> None:
        provider = ScriptedDialogueProvider(
            responses={
                "Alice": ["Move toward the red block.", "Good, now touch it."],
                "Bob": ["I see the red block ahead.", "Done, target reached!"],
            }
        )
        hub = SharedWeightNPCHub(provider)
        hub.register(
            CharacterProfile(
                character_id="alice",
                name="Alice",
                role="teacher",
                persona="Guide clearly and step by step.",
                model_name="llama3.2:3b",
            )
        )
        hub.register(
            CharacterProfile(
                character_id="bob",
                name="Bob",
                role="explorer",
                persona="Confirm what you observe in the world.",
                model_name="llama3.2:3b",
            )
        )

        self.assertEqual(hub.loaded_models(), ["llama3.2:3b"])

        turns = hub.run_dialogue(
            speaker_ids=["alice", "bob"],
            topic="finding the red block",
            rounds=2,
            world_verified_fact="The red target is 2 cells east of Bob.",
        )

        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[0].speaker_id, "alice")
        self.assertEqual(turns[1].speaker_id, "bob")
        self.assertEqual(turns[0].model_name, "llama3.2:3b")
        self.assertEqual(turns[0].provider, "scripted-offline")
        self.assertFalse(turns[0].network_used)
        self.assertEqual(
            turns[0].world_verified_fact,
            "The red target is 2 cells east of Bob.",
        )
        # Each character keeps its own separate history
        self.assertEqual(len(hub.characters["alice"].history), 4)
        self.assertEqual(len(hub.characters["bob"].history), 4)
        self.assertNotEqual(
            hub.characters["alice"].history[0]["content"],
            hub.characters["bob"].history[0]["content"],
        )

    def test_export_distillation_jsonl_writes_provenance_records(self) -> None:
        hub = SharedWeightNPCHub(ScriptedDialogueProvider())
        hub.register(
            CharacterProfile(
                character_id="c1",
                name="Guide",
                role="mentor",
                persona="Be brief.",
                model_name="qwen2.5:3b",
            )
        )
        hub.speak("c1", "What should I do first?", world_verified_fact="Door is locked.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "distill.jsonl"
            hub.export_distillation_jsonl(out_path)
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["model_name"], "qwen2.5:3b")
            self.assertEqual(record["world_verified_fact"], "Door is locked.")
            self.assertIn("response", record)

    def test_ollama_provider_validates_url_safety(self) -> None:
        local = OllamaDialogueProvider("http://localhost:11434")
        self.assertFalse(local.uses_network)

        remote = OllamaDialogueProvider("https://ollama.example.com")
        self.assertTrue(remote.uses_network)

        with self.assertRaisesRegex(ValueError, "HTTPS"):
            OllamaDialogueProvider("http://ollama.example.com")

        with self.assertRaisesRegex(ValueError, "credentials"):
            OllamaDialogueProvider("https://user:pass@ollama.example.com")

    def test_npc_dialogue_integrates_with_world_access_schema(self) -> None:
        from virtual_environment.governance import SandboxedEnclave, WorldAccessSchema
        from virtual_environment.npc_world import deliver_npc_cue
        from virtual_environment.world import SensorimotorWorld

        world = SensorimotorWorld()
        enclave = SandboxedEnclave(certified_mastery_level=1)
        access = WorldAccessSchema(world=world, enclave=enclave)
        access.reset(seed=5)

        hub = SharedWeightNPCHub(
            ScriptedDialogueProvider(responses={"Guide": ["Look east toward the target."]})
        )
        hub.register(
            CharacterProfile(
                character_id="guide",
                name="Guide",
                role="teacher",
                persona="Give short clues.",
                model_name="template-v1",
            )
        )

        turn, payload = deliver_npc_cue(
            hub=hub,
            speaker_id="guide",
            prompt="Which way should I look?",
            world_access=access,
            world_verified_fact="Target is east.",
        )

        self.assertEqual(turn.speaker_id, "guide")
        self.assertEqual(payload.auditory_cue, "Guide (teacher): Look east toward the target.")
        self.assertEqual(payload.width, 128)
        self.assertEqual(payload.height, 128)
        # Enclave governance remains strictly enforced
        with self.assertRaises(PermissionError):
            enclave.export_model_check()


if __name__ == "__main__":
    unittest.main()
