# Virtual AI Learning Environment

An early research prototype for a long-term goal: a persistent simulated world where a learning agent develops capabilities through its own interactions with the environment.

The research vision is larger than the current software. A user should eventually be able to load a compatible **untrained checkpoint** (a defined model architecture with randomly initialized weights), then let the learner develop through experience in a virtual world. Its first interface is intended to be visual observations and discrete controls such as move, look, and touch. Later curriculum stages introduce visual symbols and word formation. Once the learner demonstrates word understanding, a teacher/task panel can begin assigning tasks through dialogue; other characters may be authored or controlled by separate pretrained models such as Llama-family or provider-hosted models.

This project does **not** claim that a model becomes human, lives a real life, or learns broad language automatically. Generated episodes are still learning data in the broad sense: the distinction is that they are produced through interaction instead of supplied as a fixed external dialogue dataset. The thesis should test a small, measurable version of the idea before expanding toward a whole world.

## Research direction

Separate the interface into two panels with different permissions:

- **Progress panel:** User-only level names, scores, mastery evidence, and future curriculum. Never render it into model pixels or include it in learner inputs.
- **Teacher/task panel:** Initially presents non-verbal or directly grounded tasks the learner can act on. After measured word-identification/formation mastery (proposed around Level 3), it may send a natural-language task to the learner and display the learner's response. It may assign the next task at a Level 10 checkpoint; completing Level 15 is the proposed full-foundation gate before specialization.

The teacher panel may tell the learner what to do, but must not reveal hidden coordinates, simulator parameters, future curriculum, or the user's progress dashboard. The curriculum controller chooses and grades tasks outside the learner; it advances levels only after held-out mastery tests. This task-conversation interface is a future capability: the current policy only emits discrete movement/touch actions and does not understand or generate text.

**Working thesis direction:** *Learning Grounded Behaviors through Interaction in a Persistent Virtual World.*

**Research question:** Can an agent with randomly initialized weights learn a staged set of sensorimotor and symbolic behaviors through interaction in a virtual environment, and transfer them to held-out situations?

The end-to-end milestone plan, two-builder ownership split, shared world/learner interface, and integration gates are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

The proposed curriculum is user-facing organization, not information the learner is told about:

- **Level 1 — sensing and action:** perceive a rendered environment and learn simple movement, looking, and contact/touch actions.
- **Level 2 — visual symbols:** distinguish and identify rendered letters and symbols through interaction and feedback.
- **Level 3 — word formation:** combine symbols into specified sequences and test them in tasks.
- **Level 4 — basic logic:** solve small, observable rule-based problems using learned actions and symbols.
- **Level 5 — communication:** use learned words to interact with authored characters and accomplish simple goals.
- **Levels 6–15 — broader foundations:** progressively practice object properties, spatial relations, cause and effect, memory, planning, problem solving, social interaction, cooperation, transfer to new situations, and an integrated capstone. The exact tasks and mastery gates still need research and design.

After Level 10, the teacher/task panel could offer a guided transition task or specialization preview. Completing Level 15 is the proposed full-foundation checkpoint; then the user selects a target capability such as automation or creative work. The proposed longer journey adds schooling, college, university, and simulated work experiences relevant to that specialization, ending in an integrated simulated-life capstone. These are curriculum metaphors and task sequences, not claims that the model has a human life, consciousness, or a real qualification. The learner is not told its level or future curriculum; it receives only the current assigned task and permitted sensory feedback.

Each level needs measurable success criteria, generated experience, and held-out tests. Start with one tiny Level 1 task and compare a random policy, a scripted baseline, and the learning agent. A model needs a defined architecture, observations, actions, and learning signal; it cannot learn solely because it is placed in a world. Training fluent language from random initialization is much harder than learning constrained perception and actions.

## Sandboxed Model Containment & Multi-Schema Governance (Levels 1–10 to Level 11 3D Sandbox)

To ensure model safety and strict research boundaries, the platform enforces a phased containment and supervisory architecture:

1. **Foundation Enclave (Levels 1–10 Lockdown):**
   - The learner operates inside an isolated sandbox enclave with zero external network access, zero shell execution, and zero host filesystem tampering.
   - The model cannot escape, be promoted, or be exported until formal empirical mastery of Level 10 foundation benchmarks is certified.
2. **Level 11 Promotion (3D Sandbox Evaluation World):**
   - Completing Level 10 unlocks promotion into the Level 11 3D Sandbox World, where tasks expand into bounded spatial coordinate volumes $(x, y, z)$.
3. **The 5 Supervisory Policy Schemas:**
   - **Boundary Guard Schema:** Strictly enforces 3D spatial boundaries and parameter limits, preventing the agent from acting beyond sandbox parameters.
   - **Continuous Follow-up Supervisor Schema:** Continuously shadows and records every transition step, action decision, and environmental response.
   - **Safety & Anti-Exploit Schema:** Detects and blocks suspicious, illegal, or destructive actions (including reward-hacking loops and exploit cycling).
   - **Adaptive Fast-Growth Evaluator Schema:** Analyzes learning velocity and injects dense potential-based feedback so the agent acquires grounded skills rapidly.
   - **World Modularity & Causal Tracker Schema:** Tracks physical environmental state mutations caused by past actions to ensure persistent causal consistency.
4. **World Access & Agency Gateway Schema (`WorldAccessSchema`):**
   - Distinct from the control schemas (which restrict and monitor the model), this gateway empowers the model to **see** (visual pixel streams), **listen** (auditory/verbal cues), and **learn** (feedback and growth signals).
   - **Obedience Invariant:** The access gateway strictly obeys all supervisory schemas. Every proposed decision step is validated, clamped, and audited by the governance pipeline before being executed in the environment.

## Specialization and portable export (long-term proposal)

After foundation mastery, the user would choose a task profile, for example an automation-oriented or creative-work-oriented curriculum. Training and evaluation should be specific to that declared scope; passing one profile must not imply general competence in other work. Before export, the selected model version should pass held-out task evaluations and produce a package containing the model artifact, compatible inference runtime, required configuration, version/lineage metadata, and usage limitations.

The export prototype packages a checkpoint, inference script, checksum manifest, and Dockerfile. Building and running the image on a clean host, and exporting a validated trained model, remain unverified. A container is intended to avoid installing project dependencies into or changing the user's host Python environment, but still requires a compatible Docker engine and host resources; containers share the host kernel and are not a security boundary by themselves. GPU support, model licensing, hardware compatibility, network access, and any mounted user data must be declared. A parameterized 2D grid-world scaffold now covers Levels 41–100 across three selectable tracks (`agentic`, `generative`, `automation`) in `virtual_environment/specialization_worlds.py`, but these are lightweight task scaffolds—not trained specialist models, real qualifications, or a human-like life simulation.

## Current repository status

The repository is a starting prototype, not the complete virtual world:

- The practice environment has four fixed text scenes, a deterministic template responder, an optional OpenAI-compatible inference adapter, rubric-style feedback, and profile-scoped SQLite memory.
- A first Level 1 simulator now renders a small grid as RGB pixels and supports looking, moving, and touching a visible target. Its seeded layouts are deterministic, and the learner-facing observation omits target coordinates and curriculum metadata.
- A randomly initialized actor-critic learner, interaction trainer, baselines, held-out evaluator, and user-only Levels 1–15 curriculum dashboard are present as research prototypes. Level 2 has a visual-symbol environment. A versioned structured-goal contract (`virtual_environment/goals.py`) supports pixels-only and goal-conditioned policies; goal inputs contain only the current task goal, not a curriculum level. The paired Level 2 ablation runner compares both conditions with matched training, validation, and final-test seeds. Its first one-seed pilot (100 episodes per condition) scored 0/50 on the final test for both conditions; this shows no demonstrated benefit and is not thesis-level evidence. The teacher conversation UI and a learner that consumes/generates natural-language responses are not implemented.
- A model-export prototype generates a model package, SHA-256 manifest, inference script, and Dockerfile. Its unit test checks package generation; a real Docker image build/run and validated trained-model export have not been verified.
- The optional training workflow reviews a small synthetic text/label dataset and trains a TF-IDF/logistic-regression classifier. It is a workflow demo, not training the conversational learner or world agent.
- There is no validated claim of successful Level 1 learning or transfer yet; the model checkpoint loader, trainer, evaluator, and curriculum controller are prototypes that still need integrated, reproducible mastery evidence.
- The API adapter performs inference only; it does not train or update model weights.
- The simulation is application-level code, not a hardened operating-system sandbox.
- `virtual_world_simulator.html` is a standalone browser demonstration with manual, scripted, and blended heuristic/random controls plus a static log table of verified Python RL runs. It is not connected live to the Python learner or used for the ablation results.
- **Additional implemented modules (scaffolds & prototypes, 2026-12-31):**
  - **100-level 2D grid-world scaffold:** Levels 4–15 (`virtual_environment/foundation_worlds.py`), Levels 16–40 (`virtual_environment/intermediate_worlds.py`), and Levels 41–100 multi-path specialization tracks (`agentic`, `generative`, `automation` in `virtual_environment/specialization_worlds.py`), all wired into `make_world_for_level(level, track=...)` in `virtual_environment/trainer.py`. These are deterministic, unit-tested 8×8 grid scaffolds (`128×128×3` RGB) with zero hidden-state leakage, **not** 3D worlds or mastered tasks.
  - **6 application-level governance schemas:** `virtual_environment/governance.py` (`BoundaryGuardSchema`, `FollowupSupervisorSchema`, `SafetyAuditSchema`, `FastGrowthEvaluatorSchema`, `ModularityCausalSchema`, `WorldAccessSchema`) plus `SandboxedEnclave`. Tested in `tests/test_governance.py` (16/16 passing). This is application-level Python logic, **not** an OS/VM security sandbox.
  - **Shared-weight NPC & distillation prototypes:** `virtual_environment/npc_world.py` (`SharedWeightNPCHub`, `ScriptedDialogueProvider`, `OllamaDialogueProvider`, `deliver_npc_cue`), `virtual_environment/dialogue_curriculum.py` (templated offline Q/A), and `virtual_environment/language_student.py` (2-layer causal Transformer, 80,682 params). Live Ollama integration has not been exercised in automated tests.
  - **FastAPI backend + React UI:** `virtual_environment/server.py` serves live Python `128×128` PNG frames, track selection, and 6-schema telemetry to the React + TypeScript + Vite + Tailwind app in `frontend/`. Backend endpoint smoke test and `npm run build` (`tsc && vite build`) both passed; live end-to-end browser testing has not been run yet.
- **Honest empirical status (no mastery claimed yet):**
  - **0 / 100 levels mastered.** On Level 1, the best CPU PPO configuration (`Run 8`: mean-centered `GroupNorm` CNN, PPO + GAE + mini-batches + target-KL, opt-in shaping, `missed_touch_penalty=0.0`, 1,200 eps / 73,452 steps) reached `10–20%` rolling train and `8.0%` (2/25) stochastic held-out eval vs. `4.0%` random, but **`0.0%` (0/25) greedy held-out eval**. Adding `missed_touch_penalty=0.05` caused penalty paralysis (`touch`: 0/1,600 steps).
  - On Level 2, both pixels-only and goal-conditioned pilot runs scored **`0/50`** on held-out seeds.
  - In the CPU dialogue distillation demo (250 templated train / 50 unseen test phrasings), the 80,682-param causal Transformer dropped loss from `3.967` to `0.004` in 27.5s and copied numbers/objects, but scored **`0/50` exact match** due to a 1-token positional shift on unseen prompt lengths.

Run the React Digital World UI locally (two terminals):

```powershell
# Terminal 1: FastAPI backend (port 8000)
python -m uvicorn virtual_environment.server:app --reload --port 8000

# Terminal 2: React UI (port 5173)
cd frontend; npm run dev
```

The new sensorimotor simulator can be exercised from Python:

```python
from virtual_environment.world import SensorimotorWorld

world = SensorimotorWorld()
observation = world.reset(seed=1)
next_observation, reward, done, info = world.step("move_forward")
```

`observation.rgb` contains row-major RGB bytes with the declared width and height; `observation.task` is a readable current objective and `observation.goal` is its structured, versioned goal ID. Goal schema v1 supports the highlighted target and symbol A/B tasks (Levels 1–2); sequence-level goal conditioning remains pending a well-defined observable progress signal. The pixels-only policy ignores `goal`; the goal-conditioned policy receives its fixed one-hot encoding. Neither receives a curriculum level, dashboard, target coordinates, or other hidden world state. The goal schema provides task conditioning, not natural-language understanding or pretrained knowledge. For Level 2, both glyphs use the same color so color alone cannot identify the requested symbol.

Run the paired Level 2 experiment with:

```powershell
python -m virtual_environment.cli ablate-goal-conditioning --episodes 100 --eval-episodes 50 --output-dir goal_conditioning_ablation
```

Both arms use the same model-initialization seed and training/validation seeds. Checkpoint selection uses validation seeds; the final test uses a separate seed range (by default immediately after validation). The command writes separate checkpoints/manifests and an `ablation_report.json`. Use multiple initialization seeds and adequate training budgets before making thesis conclusions. The teacher conversation UI and a learner that consumes/generates natural-language responses are not implemented. Later NPCs may use separately configured model adapters; they are not the from-scratch learner, and their provider/version, network use, credentials, cost, and context must be controlled and documented.

These features remain useful as prototypes for scene representation, feedback, memory, and experiment tracking. They must not be presented as evidence that the larger thesis objective has already been achieved.

## Try the current prototype

Requires Python 3.11 or later. The basic scene demo uses the Python standard library and makes no network requests:

```sh
python -m virtual_environment.cli
```

Run the test suite:

```sh
python -m unittest discover -s tests -v
```

### Optional classifier workflow

This is separate from the proposed world-learning experiment. It trains a small classifier from the bundled synthetic examples; it does not train a generative model or learn from simulated life.

Install the optional dependency:

```sh
python -m pip install -e ".[training]"
```

Review the demo dataset:

```sh
python -m virtual_environment.cli dataset-review --spec examples/intent-classification.spec.json --dataset examples/dialogue-intents.jsonl --workspace training-workspace
```

The review must be explicitly approved before the classifier can train. The dataset, commands, and limitations are documented in the existing CLI help and implementation modules.

### Optional model inference

The existing adapter can call a configured OpenAI-compatible endpoint. It sends the current curated scene to that endpoint; it does not update model weights. Set credentials in the process environment, never in source code:

```powershell
$env:MODEL_API_KEY = "your-key"
$env:MODEL_NAME = "your-model-name"
$env:MODEL_BASE_URL = "https://your-provider.example/v1"
python -m virtual_environment.cli --model api
```

Review the provider's data-handling terms before sending private information. The endpoint must use HTTPS unless it is on localhost.

## Proposed research architecture

Keep the following parts distinct so the learner cannot access hidden simulator state or user-only curriculum metadata:

1. **World simulator:** Owns rules and full state. It renders observations and applies actions, but never exposes hidden state directly to the learner.
2. **Sensors and controls:** Provide rendered pixels and defined actions such as look, move, or touch. Extra tactile or proprioceptive feedback must be a declared observation channel.
3. **Learner:** Receives the current objective, permitted observations, and feedback; produces actions. It does not receive a curriculum-level identifier or sandbox configuration.
4. **Curriculum controller and panels:** The controller selects tasks, measures mastery, and unlocks the next task. The user-only progress panel shows level names and evidence; the separate teacher/task panel sends only the current objective to the learner and later accepts its text response after language capability exists.
5. **World characters:** Authored characters provide reproducible interactions. Optional pretrained-model NPCs use separately configured, versioned adapters; they are not the from-scratch learner.
6. **Experience and evaluation:** Record generated observations, actions, outcomes, and model updates. Use held-out tasks and world configurations to test learning and transfer.

## Research references

- Ha and Schmidhuber, [“World Models” (2018)](https://arxiv.org/abs/1803.10122): learned environment representations and compact policies in simulated control tasks.
- Wang et al., [“ScienceWorld: Is your Agent Smarter than a 5th Grader?” (EMNLP 2022)](https://aclanthology.org/2022.emnlp-main.775/): interactive text-based scientific tasks and evidence about grounded learning on that benchmark.
- Jansen et al., [“DISCOVERYWORLD: A Virtual Environment for Developing and Evaluating Automated Scientific Discovery Agents” (NeurIPS 2024)](https://arxiv.org/abs/2406.06769): diverse simulated challenges and task-based agent evaluation.

These works motivate specific design choices; none establishes that a model can acquire human-like general intelligence by simulating an entire life or that this approach is generally faster than conventional training.

## Limitations and responsible claims

The current scenes and synthetic classifier data are too small to support claims about general intelligence, human-like development, or real-world competence. A simulated reward can be incomplete, and an agent can exploit it without learning the intended behavior. Model-driven characters can introduce inconsistent experiences. Training from scratch, particularly for natural language, may require far more compute and learning signal than this project has demonstrated.

State claims narrowly: name the learner, environment, training signal, task distribution, baselines, compute, and evaluation scope. Report failures and untested capabilities. Keep users in control of data use and do not treat simulated experience as automatically valid or safe training data.

## Verified Experimental Integrity & 3-Seed Comparison (2027-01-01)

- **Trustworthy foundation:** `virtual_environment/certification.py` enforces manifest-backed promotion (disjoint seeds, schema versions, checkpoint + trace SHA-256 verification) and blocks direct score certification. `virtual_environment/governance.py` declares `application-level-python-wrapper` (`os_sandbox_active=False`) and neutralizes out-of-bounds actions cleanly.
- **Unified routing & manifests:** `WorldTrainer` routes both training and evaluation through matching `ActionRouter` instances (`unguided` vs `governed`, isolated eval router) and writes `level`, `model_config`, `initialization_seed`, `history`, `eval_mode`, `checkpoint_sha256`, and `trace_sha256`.
- **Monitoring baseline:** `DeterministicMonitorBaseline` (`is_learned_model=False`, alias `TinyMonitorModel`) independently verifies real manifests & JSONL traces without claiming to be a learned model.
- **Artifact-only branch evaluation & 3-seed Level 1 comparison (`seeds=[7, 19, 42]`, 60 eps/branch, CPU):**
  - `unguided`: train `10.0% ± 3.3%`, held-out eval `0.0%`, `28.41s` (`132.7 steps/s`), `0` safety flags, fitness `0.2958 ± 0.0063`, `2/3` wins.
  - `governed`: train `13.3% ± 3.3%`, held-out eval `0.0%`, `37.06s` (`99.9 steps/s`, +30.4% overhead), `248.3` boundary interceptions, `0` safety flags, fitness `0.2936 ± 0.0023`, `1/3` wins.
  - Held-out greedy Level 1 mastery remains **`0.0%`** on both modes at 60 episodes.

## 2x2 Factorial Validity Update (2027-01-01)

- Implemented Corrections **A–E** from [VE_EXPERIMENTAL_VALIDITY_CORRECTIONS.md](VE_EXPERIMENTAL_VALIDITY_CORRECTIONS.md): independent `enable_governance` / `enable_shaping` flags, standalone raw-JSONL verifier (`independent_verifier.py`), server-owned HMAC artifact registry (`artifact_registry.py`), strict parent-child lineage hashing, and separate `state_coverage` / `action_diversity` / `mean_steps_to_success` metrics.
- **43/43 Python tests + React `tsc && vite build` passed.**
- **2x2 Factorial Level 1 Pilot (`seeds=[7, 19, 42]`, 60 eps/arm, 12/12 `VERIFIED`, 6m 59s CPU):**
  - `baseline`: train `5.6% ± 5.1%`, eval `0.0%`, `30.13s` (`124.4 steps/s`)
  - `governance_only`: train `10.0% ± 6.7%`, eval `0.0%`, `36.97s` (`99.3 steps/s`), `388.3` intercepts, `0` safety flags
  - `shaping_only`: train `5.6% ± 1.9%`, eval `0.0%`, `30.43s` (`122.0 steps/s`)
  - `combined`: train `3.3% ± 3.3%`, eval `0.0%`, `36.70s` (`101.2 steps/s`), `406.0` intercepts, `0` safety flags
  - Governance overhead: **`+6.56s`** (`-22.9 steps/s`). Held-out greedy eval remains **`0.0%`** across all 4 arms; no superiority is claimed.
