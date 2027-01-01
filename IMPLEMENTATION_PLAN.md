# Research and Implementation Plan

This document aligns the repository with its intended research direction: investigate whether an agent initialized from scratch can develop defined behaviors through interaction with a persistent virtual world. It separates the long-term vision from the current prototype and proposes staged work that can produce a defensible master's thesis.

## 1. Research goal and boundaries

### Long-term vision

Allow a user to load a compatible untrained checkpoint: a defined architecture with randomly initialized weights, not a pretrained model. The learner begins with rendered visual observations and discrete controls such as look, move, and touch. Later curriculum stages introduce symbols and words. Once word understanding is demonstrated, a teacher/task panel can communicate tasks to the learner in language. Characters in the world may be scripted or controlled by separate, well-trained models through provider adapters; these character models are not the from-scratch learner.

The world is a training and evaluation environment, not a claim that the model has human experiences or consciousness. A simulated “life” is a sequence of defined interactions and state changes. Keep user-only progress (level names, scores, dashboard) and hidden simulator parameters away from the learner. The learner receives the immediate task—initially through visual/sensory cues, later through language when it can understand it—and the feedback needed to act.

### Thesis-sized research question

> Can an agent with randomly initialized weights learn staged sensorimotor and symbolic behaviors through interaction with a virtual environment, and transfer them to held-out situations?

The question must name a task family, learning algorithm, observation and action spaces, training signal, compute budget, and transfer tests. The thesis should not claim broad human-like language ability unless that capability is separately defined and evaluated.

### Clarifying “without datasets”

The initial experiment can avoid importing a fixed, pre-collected dialogue corpus. Instead, the simulator generates episodes as the learner interacts with it. An episode may include observations, actions, rewards, dialogue turns, and world outcomes. These episodes are still training experience/data in the broad technical sense. The precise claim is **learning from online, procedurally generated interaction rather than a supplied static dialogue dataset**.

Interaction traces are generated experience and are still training data in the broad sense. The project's distinction is that it does not begin with a fixed, externally supplied dialogue corpus. A model initialized randomly still needs a defined architecture, representation, objective, and learning signal. The first experiment should test visual sensing and a bounded action policy before attempting fluent language generation from scratch.

## 2. Current baseline

The repository currently provides:

- Four fixed conversation scenes, a template responder, optional remote chat-completions inference, deterministic rubric feedback, and local profile memory.
- A separate workflow for reviewing a small synthetic text-classification dataset and training a TF-IDF/logistic-regression model.
- An initial deterministic Level 1 grid simulator with RGB pixel observations and look, move, and touch actions. Seeded layouts and learner-facing observation boundaries have focused unit tests.
- Unit tests for those existing features.

It does **not** provide a trained visual learner, checkpoint loading, online learning, model-weight updates from interaction, a curriculum progression controller, a persistent society, a from-scratch language model, reinforcement-learning training, or held-out world-transfer evaluation. Keep the classifier as an optional workflow example; do not make it the core thesis trainer.

## 3. Experimental principles

1. **Define learning operationally.** A learner improves only if it performs better on a specified measure after interaction, not merely because its prompt, memory, or context grew.
2. **Separate environment and learner.** The simulator controls state transitions and returns observations. The learner selects actions. Evaluation code measures outcomes independently.
3. **Start with controlled characters.** Scripted characters and seeded world rules make experiments repeatable. Add model-driven characters only as a separately measured source of interaction variation.
4. **Test transfer.** Hold out combinations of locations, character traits, object states, and task instances. Avoid evaluating only on memorized scripts.
5. **Use baselines.** Compare a random policy, a hand-scripted policy, and the learning agent under comparable environment and interaction budgets.
6. **Track resources and uncertainty.** Record episodes/steps, elapsed time, hardware, seeds, success rates, and variability across runs.
7. **Constrain claims.** Results apply only to the tested tasks and world distribution. A simulated reward does not establish human-like understanding or real-world safety.

## 4. Proposed staged work

Stages are ordered dependencies, not percentage completion scores. Keep the implementation local and small until evidence justifies expanding it.

The interface has separate roles: a user-only progress panel shows level names, scores, and mastery evidence; a teacher/task panel communicates the current objective to the learner and receives its response once the learner can understand words. The learner never receives its level number, future curriculum, progress dashboard, hidden world state, or sandbox parameters. A separate curriculum controller selects tasks and evaluates mastery.

The long-term product vision continues beyond the first 15 foundation levels: the user selects a specialization (for example automation or creative work), then the learner practices through progressively advanced school, college, university, and simulated-work curricula, followed by an integrated simulated-life capstone. These are metaphors for staged task curricula, not real degrees, employment, human life, or evidence of consciousness. Define tasks and gates per specialization; success in one must not imply untested competence in another. Finally, a user may export a validated model and its compatible runtime as a Docker image intended to run without installing project dependencies into or otherwise changing the host Python environment.

### Two-part implementation plan: exact next steps

The two parts have separate owners and files. Complete Part 1, Step 1 together to freeze the interface; after that, work can proceed independently. Integrate and test at each handoff before moving to the next numbered step. The full long-term goal remains Levels 1–15, user-selected specialization, education/work curriculum, a bounded simulated-life capstone, and eventual Docker export.

#### Part 1 — You + Copilot: build the world and learning environment

1. **Freeze the world and task-channel interfaces with the teammate.** `PixelObservation` contains rendered RGB, a display-oriented current-task string, and an optional `GoalSpec` from the versioned schema in `virtual_environment/goals.py`. Goal schema v1 encodes the highlighted-target and A/B-symbol goals only; it has no level/stage field. Sequence-goal conditioning waits until sequence progress is observable without exposing a curriculum stage. The model's action is returned to `world.step(action)`. The separate teacher/task message contract in `virtual_environment/task_channel.py` handles grounded/text presentation and action/text responses; it is not the structured RL goal input.
2. **Finish and test the Level 1 world.** Verify seeded resets and complete action traces are reproducible; validate every action; define success, failure, step limit, and reward; make sure stepping after termination fails clearly. Keep the learner's observation limited to rendered pixels and the current objective.
3. **Keep internal state and user progress private, while preserving the task channel.** Keep target coordinates, seed, full world state, future objectives, level number/name, and user progress dashboard out of learner inputs. The teacher/task panel is different: it intentionally sends only the current task, first as visual/sensory objectives and later as text after word mastery. Add tests that distinguish permitted current-task content from forbidden progress/privileged metadata.
4. **Create distinct progress and teacher/task panels.** The progress panel shows the user curriculum level and mastery evidence only. The teacher/task panel starts with the learner's current sensory objective; after measured word-identification/formation mastery (proposed around Level 3), it may assign tasks using language and receive text responses. Unlock levels only after held-out mastery tests on fresh variations.
5. **Add later world levels one at a time.** Define the task and held-out mastery test before implementation. Add visual symbols, word formation, logic, then dialogue with scripted characters. After the learner has demonstrated reliable interaction, add optional model-controlled characters behind provider adapters. Keep their model version and randomness controlled in research runs.
6. **Build the advanced world after foundation evidence.** Add a user-selected specialization (such as automation or creative work), followed by bounded school, college, university, role-specific simulated-work, and persistent capstone tasks. Do not label these real degrees or real life.
7. **Prepare the eventual portable export.** Once the learner and inference interface are stable, coordinate with the teammate on a frozen model package and use the Docker extension to build/run an image. Document hardware, licenses, permissions, and host requirements; do not modify host Python dependencies.

**Part 1 handoffs:** Give the teammate the Level 1 world contract and tests, then review the task-channel v1 fields and Level 3 text gate before training text-conditioned or text-generating behavior. Supply held-out tasks/mastery criteria before each later level. Do not change either interface without agreement.

#### Part 2 — Teammate: build and evaluate the learner

1. **Confirm the learner contract and hardware. [COMPLETED]**
   - **Hardware Confirmed:** CPU-only PyTorch (v2.13.0+cpu, 0 CUDA GPUs, Windows x86_64).
   - **Observation Contract:** `PixelObservation(width=128, height=128, rgb=bytes, task=str, goal=GoalSpec | None)`; goal schema v1 includes only the highlighted target and A/B symbol goals.
   - **Action Vocabulary:** 7 discrete actions: `look_left`, `look_right`, `move_forward`, `move_backward`, `move_left`, `move_right`, `touch`.
   - **Model Architecture:** Lightweight convolutional Actor-Critic with an optional, randomly initialized goal encoder; both ablation arms use the same architecture and the pixels-only arm receives a zero goal vector.
   - **Weight Initialization:** Pure random initialization ($\theta \sim \text{Orthogonal} / \mathcal{N}(0, \sigma^2)$); zero pretrained checkpoints.
   - **Checkpoint Format:** Standard PyTorch `.pt` containing `model_state_dict`, `optimizer_state_dict`, hyperparameters, step count, and random seed manifest.
2. **Implement baselines first. [COMPLETED]**
   - Implemented `virtual_environment/baselines.py` containing `RandomPolicy` and `ScriptedVisualPolicy`.
   - Verified that policies operate strictly on `PixelObservation.rgb` without reading hidden simulator state.
   - Verified via unit tests in `tests/test_baselines.py` (3/3 passing).
   - **50-Seed Benchmark Results:**
     - **Random Policy:** $4.0\%$ success rate, $63.14$ mean steps, $2.41$ ms/step latency (lower bound).
     - **Scripted Heuristic Policy:** $100.0\%$ success rate, $7.28$ mean steps, $4.88$ ms/step latency (theoretical upper bound).
3. **Build a separate learner package. [COMPLETED]**
   - Implemented standalone package `virtual_environment/learner/` (`agent.py`, `models.py`, `__init__.py`).
   - Implemented `PixelPolicyNetwork`: PyTorch ConvNet Actor-Critic (Conv2D spatial encoder + policy and value heads).
   - Implemented `Learner.act(observation)` and `Learner.update(batch)` using Policy Gradient (REINFORCE) with value baseline.
   - Tested in `tests/test_learner.py` (3/3 passing): verified valid action selection, real parameter weight updates via backprop, and checkpoint save/load integrity without reading any hidden simulator state.
4. **Train on generated interaction. [COMPLETED]**
   - Implemented `virtual_environment/trainer.py` (`WorldTrainer`).
   - Integrated CLI command: `python -m virtual_environment.cli train-world --episodes N`.
   - Collects online interaction episodes, computes policy gradient losses, updates neural weights, and writes `run_manifest.json` tracking seeds, hardware, losses, and learning curves.
   - Tested in `tests/test_trainer.py`.
5. **Prove the weights and behavior change. [COMPLETED]**
   - Confirmed parameter update via backprop (`torch.norm(updated - initial) > 0`).
   - Verified that saved model checkpoints (`.pt`) reload reliably with full metadata.
   - Tested in `tests/test_learner.py`.
6. **Evaluate transfer independently. [COMPLETED]**
   - Implemented `virtual_environment/evaluator.py` (`ResearchEvaluator`).
   - Integrated CLI command: `python -m virtual_environment.cli evaluate-checkpoint --checkpoint ...`.
   - Generates publication-ready comparative metrics and markdown tables benchmarking the learned agent against Random and Scripted baselines on held-out seeds.
   - Tested in `tests/test_evaluator.py`.
7. **Extend only after each gate passes. [PILOT RUN COMPLETED; EXTENDED EXPERIMENT PENDING]** For every new level or specialization from Part 1, add a separate training/evaluation configuration, check retention of earlier skills, and evaluate on held-out task variations before claiming mastery.
7.**Extend only after each gate passes. [PILOT RUN COMPLETED (0/50 HELD-OUT SUCCESS); DIAGNOSTICS ACTIVE]**
   - Initial 100-episode Level 2 ablation pilot yielded 0/50 ($0.0\%$) held-out success on both pixels-only and goal-conditioned models.
   - Mastery is not claimed; current focus is diagnosing the learning failure (reward sparsity and penalty avoidance) using Level 2 baselines and diagnostic task variations before scaling.
8. **Prototype model packaging. [IMPLEMENTED; CONTAINER VALIDATION PENDING]**
   - Implemented `virtual_environment/export.py` (`export_model_package`).
   - Integrated CLI command: `python -m virtual_environment.cli export --checkpoint ... --output-dir ...`.
   - Generates a checkpoint package, standalone `inference.py` runtime, SHA-256 manifest, Dockerfile, and run documentation.
   - `tests/test_export.py` verifies generated package files and checksum shape. Building/running the Docker image and validating export of a trained model remain future acceptance gates.
9. **Sandboxed model containment and multi-policy governance. [IN PROGRESS]**
   - Implement an isolated execution enclave for the learner during Levels 1–10: the model cannot access external networks or host filesystem resources and remains locked in containment until Level 10 foundation mastery is formally certified.
   - Define the Level 11 3D sandbox promotion gate with strict bounding volumes $(x, y, z) \in [\mathbf{b}_{\min}, \mathbf{b}_{\max}]$.
   - Implement the 5 supervisory policy schemas:
9.**Sandboxed model containment and multi-policy governance. [PROTOTYPE IMPLEMENTED; APPLICATION-LEVEL]**
   - Implemented application-level action-interceptor prototype (`SandboxedEnclave`) in Python: enforces action invariants, boundary clamping, and export gating within the application workflow (not an OS-level sandbox).
   - Documented the proposed Level 11 3D sandbox promotion gate as a long-term research milestone.
   - Implemented and unit-tested the 6 governance schemas in `virtual_environment/governance.py`:
     1. `BoundaryGuardSchema`: Clamps and intercepts out-of-sandbox actions.
     2. `FollowupSupervisorSchema`: Continuously shadows and records trajectory transitions in real time.
     3. `SafetyAuditSchema`: Intercepts illegal/suspicious actions and prevents reward hacking.
     4. `FastGrowthEvaluatorSchema`: Dynamic learning velocity tracker and potential-based reward shaping.
     5. `ModularityCausalSchema`: Environmental state-action graph tracker maintaining causal consistency.
     6. `WorldAccessSchema` & `SensoryPayload`: Grants the model mediated access to see (pixels), listen (auditory cues), learn (shaped feedback), and propose decision steps, while strictly obeying the supervisory schemas.

**Part 2 handoffs:** Provide Part 1 with baselines and resource estimates after Step 2, the trained/checkpointed Level 1 learner after Steps 4–5, and a reproducible held-out evaluation report after Step 6. Request contract changes rather than making them independently.

**Rules for both parts:** Use separate branches or module ownership; merge at the handoffs above; run focused tests on each change and the full suite at integration points. If a mastery/evaluation gate fails, fix the task, reward, observations, or learner before expanding the world. The Level 1 experiment stays local and offline; pretrained-model characters and Docker image validation are later work.

### Stage A: Thesis specification and baseline audit

*Work* *

- Write a concise thesis protocol: question, hypothesis, task family, learner, training signal, hardware budget, baselines, metrics, and exclusions.
- Define the checkpoint contract: supported architecture and tensor format, randomly initialized weights, and explicit verification that no pretrained weights are loaded.
- Audit the current CLI, scenes, memory, and classifier so reusable components and unrelated demo components are clearly marked.

**Acceptance evidence**
.
-The hypothesis can be falsified by measurable outcomes.
-The first experiment fits the available GPU/time budget.
-The proposed claims distinguish interaction-generated episodes from a pre-collected corpus.
-The learner receives no curriculum labels or hidden simulator configuration, while still receiving its permitted current task.

### Stage B: Minimal world contract

**Status:** Level 1 contract v1 implemented and verified: seeded pixel observations and action traces replay deterministically; the success, invalid-action, and timeout behaviors are tested. Richer world rules, configurable sensors/actions, and extended evaluation remain open.

*Work* *

- Define deterministic `reset(seed)` / `step(action)` operations with rendered observation, reward or outcome, terminal condition, and simulator-only metadata.
- Define Level 1 sensors and controls: rendered pixels plus a documented discrete action space for look, move, and touch/contact. Do not silently provide object identity or hidden coordinates as model inputs.
- Represent world state, collision/contact rules, and events explicitly. Keep authoritative state independent of rendered pixels and model-generated content.
- Create one simple room with a few visible objects and reachable goals. Start with fixed layouts, then add seeded variations.
- Keep scripted characters out of the first sensorimotor task; add them in the communication curriculum stage.

*Acceptance evidence* *

- Same-seed reset and full action-sequence replay produce exactly equal observations, rewards, terminal states, and evaluator info.
- Initial observations expose RGB pixels, the current goal, and a display task string without target coordinates or curriculum metadata.
- Unknown actions, timeout termination, post-terminal stepping, and the success path have focused unit tests.
- The observation/action/reward contract is explicit enough for the learner and baseline policies to run against the same world.

### Stage C: Learning interface, progression, and episode logging

*Work* *

- Define the learner's declared observation and action interface; start from pixels and discrete controls.
- Separate two panels: a user-only progress panel, and a teacher/task panel that may send the learner its current objective. The user progress panel is never included in model inputs or pixels.
- Before word mastery, issue Level 1–3 objectives through grounded visual/sensory cues. After measured word-identification and word-formation mastery (proposed around Level 3), pilot natural-language task assignment and text responses through the teacher/task panel.
- Treat the current task message as authorized input, but do not expose level numbers/names, future tasks, scores, hidden coordinates, seed, sandbox parameters, or evaluator metadata. Define the task payload separately from `PixelObservation` before adding language conditioning.
- Use Level 10 as an optional transition/preview checkpoint for an advanced task. Use completion of Level 15 as the formal foundation-complete gate before user-selected specialization and school/college/university/work curricula.
- Store episode traces containing configuration/seed, observations, actions, outcomes, model version, and steps. Keep privileged configuration in a separate evaluator-only record.
- Keep generated trace data distinct from user profile memory and from the existing classifier dataset workflow.
- Make reset, pause, replay, and episode export deterministic.
- Implement curriculum progression separately from both panels. Record what task was assigned and the learner's response, but do not provide dashboard state to the learner.
- Unlock the next objective only from explicit mastery criteria evaluated on fresh task variations, not from a single memorized success.

*Acceptance evidence* *

- Replaying a trace reconstructs the same transitions.
- Logs are sufficient to calculate metrics without relying on free-form narrative summaries.
- A full episode can be run and inspected with no network access.
- Tests verify the user-only progress panel is not rendered into learner pixels and learner inputs contain no curriculum labels or privileged simulator configuration.
- A word-ready learner can receive only the current natural-language task through the teacher/task interface; before that readiness gate, it receives grounded visual/sensory tasks.

### Proposed user-facing curriculum

| User-visible level | Learner's task (without level metadata) | Example mastery evidence |
| --- | --- | --- |
| 1. Sensing and action | Act on rendered scenes using look, move, and touch/contact controls | Reach, contact, or avoid target objects across held-out layouts |
| 2. Symbol identification | Distinguish rendered letters/symbols from visual observations | Identify symbols across changes in position, size, and presentation |
| 3. Word formation | Arrange or select symbols to satisfy a displayed objective | Form target sequences on unseen examples without position memorization |
| 4. Basic logic | Solve small rule-based tasks using observations and learned actions | Correctly apply a rule to held-out combinations |
| 5. Scripted communication | Interact with authored characters to achieve a goal | Complete held-out social tasks with varied scripted responses |

These are research hypotheses, not current features. Levels 6–15 are intentionally broad placeholders until the initial experiments identify suitable tasks. Each level requires a defined observation format, action space, feedback signal, held-out tests, and an external advancement threshold.

### Long-term curriculum after Level 15

1. **User-selected specialization:** Capture the target profile (for example automation or creative work), intended tasks, boundaries, and evaluation criteria. Do not silently generalize the selected profile to unrelated work.
2. **Schooling stage:** Introduce prerequisite concepts and simple supervised-by-environment tasks using generated scenarios.
3. **College stage:** Combine concepts across longer tasks, tools, constraints, and multi-step plans.
4. **University stage:** Use less-guided projects, novel combinations, and explicit evaluation of reasoning and transfer.
5. **Simulated work:** Practice role-specific tasks with scripted colleagues, clients, or systems; track quality, reliability, and constraint adherence.
6. **Integrated simulated-life capstone:** Run a bounded, persistent sequence of tasks and events that evaluates memory, planning, adaptation, and specialization-relevant performance. “Life” means a simulated task history only.
7. **Evaluation and export:** Freeze a model version, run held-out specialization-specific tests, record limitations and lineage, and package the artifact with a compatible inference runtime.

The user-only progress panel remains outside learner observations. The teacher/task panel is intentionally learner-facing after the language-readiness gate: it supplies only the current task and receives a response. The learner does not receive its stage name, degree-like status, future objectives, scores, or hidden simulator configuration. Level 10 may offer a guided transition task; Level 15 mastery is the proposed full-foundation gate before specialization. Advancement requires predeclared, held-out mastery criteria; time spent or accumulated points alone do not establish competence.

### Teacher/task panel and character-model roles

- **Teacher/task panel:** A controlled task channel owned by the curriculum system. Before word mastery it presents visual/sensory goals; after word mastery it can present a current task as text and accept the learner's text response. Text input/output requires the learner to implement language conditioning and generation; the current 7-action policy does not do this.
- **User progress panel:** Human-only display of level, scores, mastery evidence, and roadmap. Never include these values in learner prompts, inputs, or rendered observations.
- **Scripted characters:** First choice for reproducible interactions and controlled research comparisons.
- **Model-controlled characters:** Optional NPCs backed by separately configured, already-trained models (for example a locally hosted Llama-family model or an authorized provider endpoint such as Gemini or Claude). Keep each NPC behind a provider-neutral adapter; record model/provider/version, prompt/configuration, sampling settings, and whether a network call occurred. Obtain credentials securely, respect model licenses/provider terms, disclose external data transfer, and do not send private learner logs by default. These NPCs simulate conversation partners; they do not train or replace the from-scratch learner.
- **Task handoff timing:** Pilot teacher-assigned language tasks after word mastery. At Level 10, offer an optional user-visible transition/preview; at Level 15, after the foundation mastery gate passes, let the user choose a specialization and begin its advanced curriculum.

For causal evaluation, begin with scripted NPCs. Add model-controlled NPCs in a separate experimental condition because their stochastic outputs, provider changes, network latency, and costs can affect reproducibility.

### Portable model export

**Goal:** Let a user run a validated trained model through a Docker image without installing this project's Python dependencies into or otherwise modifying the host Python environment.

**Required package contents:** exact model artifact and checksum; compatible inference entry point and locked dependencies; model/task configuration; version, training lineage, and evaluation summary; resource and hardware requirements; license and usage limitations; documented input/output contract.

*Acceptance evidence* *

- Build and run the image from a clean supported host with Docker available, without changing its system Python packages or repository files.
- The packaged runtime loads the intended model version and passes smoke tests and representative inference tests.
- CPU/GPU requirements are explicit; GPU use is optional and only enabled through user-configured container runtime access.
- The container runs with least privilege, no unnecessary network access, read-only model files, and explicit mounts for user data.
- The export includes checksums and a manifest so the user can verify artifact identity and provenance.

Docker avoids dependency installation into the host Python environment; it does not mean “no environmental requirements.” A compatible Docker engine, host kernel, CPU/GPU, disk, memory, and user-granted mount/device access are still required. Container isolation is not a complete security boundary. Do not promise byte-for-byte identical behavior across different hardware or drivers.

### Stage D: First from-scratch learner

*Work* *

- Select the simplest algorithm compatible with the task and local GPU; benchmark before selecting a larger framework.
- Start with a small visual policy over declared pixel observations and discrete actions. Add an optional structured current-goal input, with no curriculum stage identifiers; initialize its weights randomly and record the goal-schema version.
- On Level 2, keep the A/B glyph color identical so the target cannot be found from color alone. Compare a pixels-only policy with a goal-conditioned policy using the same initialization seed, training seeds, validation seeds, final held-out test seeds, architecture, reward, and interaction budget. Do not select checkpoints on final test outcomes.
- Do not condition sequence tasks on hidden sequence progress. First represent progress in learner-visible feedback or observation, then version the goal contract.
- Run controlled learning experiments against random and scripted policies using matched episode budgets.
- Keep pretrained-model characters out of the first causal experiment; they can be added later as a world-complexity condition.

*Acceptance evidence* *

- Model parameters or policy state actually update from interaction-generated experience.
- A learning curve records task performance versus episodes/steps and compute.
- The paired Level 2 ablation writes machine-readable results with matching seeds and schema versions; report both conditions even if neither learns.
- Results repeat across multiple seeds where feasible; failed and unstable runs are retained in the report.

**Initial ablation pilot:** With initialization seed 7, 100 training episodes per condition, and 50 final test seeds, pixels-only and goal-conditioned both scored 0/50. This is a pipeline pilot only; it provides no evidence that goal conditioning improves learning. The detailed run records are in `goal_conditioning_ablation/seed_7/`.

### Stage E: Generalization and research evaluation

*Work* *

- Partition world configurations into training and held-out evaluation sets, not just individual dialogue strings.
- Measure task success, invalid-action rate, interaction efficiency, and performance on held-out combinations.
- Compare learner, random, and scripted baselines under the same interaction and evaluation budgets.
- Report repeated-run variability and clearly identify any tuning performed on validation worlds. Keep final test worlds untouched during development.
- Add ablations only when thesis time permits: persistence versus reset, procedural variation versus fixed scripts, or interaction learning versus a non-learning policy.

*Acceptance evidence* *

- Evaluation code is separate from training and cannot update the learner.
- Metrics are calculated from machine-readable outcomes and can be reproduced from recorded seeds/configuration.
- Conclusions state effect size, uncertainty, limitations, and the exact world/task scope.

### Stage F: Expand the world carefully

Only after the first experiment works, add persistent schedules, relationships, needs, richer locations, more character archetypes, and longer-term consequences. Add scripted character interactions at the communication stage. Introduce pretrained-model-controlled non-learner characters only behind an explicit interface; record model/version/settings and keep these interactions out of deterministic baseline comparisons unless controlled.

Do not build an entire planet, 3D graphics, multi-user platform, or open-ended society before measuring whether the smaller world teaches anything.

*Acceptance evidence* *

- Each world feature is linked to a testable learning or evaluation question.
- Complexity improves a stated metric or enables a justified experiment.
- Nondeterminism, inference cost, and privacy effects of model-controlled characters are documented.

### Stage G: Specialization, advanced curriculum, and export (long term)

*Work* *

- Define specialization profiles from user requirements, including supported tasks, prohibited or out-of-scope uses, and profile-specific evaluation.
- Expand the foundation curriculum only when each added level has a justified learning objective and independent mastery test; then prototype the schooling/college/university/work sequence as increasingly complex task distributions.
- Define the simulated-life capstone as a bounded set of persistent tasks with measurable outcomes, not a claim about a human life.
- Validate and harden the existing model-package/Dockerfile prototype only after there is a trained learner and a stable inference contract.

*Acceptance evidence* *

- Every specialization has held-out evaluations and documented limitations; a pass in one profile does not imply a pass in another.
- The curriculum panel exposes progress only to the user; tests confirm that learner inputs contain no hidden stage metadata.
- A trained model can be exported from a clean checkout and run in a Docker container without modifying host Python dependencies.
- Export metadata identifies model checksum, training lineage, evaluation results, runtime dependencies, license, and resource requirements.
- Container permissions, mounts, networking, and optional GPU access are minimal and explicit.

## 5. Component responsibilities

| Component | Responsibility | Not its responsibility |
| --- | --- | --- |
| World simulator | State, time, rules, events, observations, consequences | Choosing the learner action or scoring its own success without an independent metric |
| Learner | Choose actions from observations and update through the declared learning algorithm | Changing world rules or accessing hidden evaluation state |
| Curriculum controller | Select current objective, measure mastery, and unlock tasks | Passing level names, future tasks, scores, or hidden world configuration into learner input |
| Teacher/task panel | Deliver only the current objective to the learner; accept responses after language capability exists | Showing the user progress dashboard or privileged simulator/evaluator state |
| User progress panel | Show level names, progress, scores, and evidence to the human user | Being rendered into learner pixels or used as learner input |
| Scripted characters | Reproducible, inspectable responses and behavior | Standing in for all human behavior |
| Model-driven characters (later) | NPC behavior via versioned, provider-neutral adapters to separate pretrained models | Being the learner, trainer, evaluator, or a source of guaranteed truth |
| Learning signal | Encode defined task outcomes or rewards | Guaranteeing that rewarded behavior is desirable in all contexts |
| Episode log | Record generated interaction and experiment lineage | Treating every generated episode as correct or approved |
| Evaluator | Measure held-out outcomes and compare baselines | Training the learner on final test worlds |

## 6. Initial evaluation design

Define evaluation before training begins. A minimal study should include:

- **Task:** one or a few explicit goals with measurable completion conditions.
- **Training distribution:** seeded scenarios or world configurations from which interaction episodes are generated.
- **Held-out distribution:** different combinations or parameter ranges reserved for transfer evaluation.
- **Baselines:** random action selection and at least one transparent scripted policy.
- **Primary metric:** task completion rate after a fixed number of interaction steps or episodes.
- **Secondary metrics:** learning curve, invalid-action rate, steps to completion, and compute/time.
- **Replicates:** multiple seeds, with mean and variation or confidence intervals appropriate to the number of runs.
- **Ablations:** compare one world feature at a time only if practical, such as persistent state versus episodic reset.

Do not infer learning from training reward alone. A policy may exploit a flawed reward or memorize training configurations; held-out task outcomes are essential.

## 7. Data, memory, and privacy boundaries

The no-fixed-corpus goal does not remove data responsibilities. Interaction traces can still contain personal information if users or external services contribute it. Keep the initial experiment synthetic and local. Do not send episode content to external model providers without explicit review. Treat model-produced dialogue as untrusted text, not executable instructions. Separate learner state, world state, user memory, and experiment logs.

The existing SQLite student memory is for the current practice prototype; it is not a training buffer for a from-scratch learner. A future experience store must have an explicit schema, retention policy, reproducibility record, and tests for which data can enter training.

## 8. Technology guidance

Choose technology only after the stage's contract and resource needs are known:

- Keep the initial world as ordinary Python state-transition code and test it deterministically.
- Reuse the current Python project structure where suitable; avoid adding a 3D engine before the research question requires one.
- A Gymnasium-compatible API may help if the chosen learner uses standard single-agent RL tooling; it is an interface choice, not a learning method.
- Use a small framework/library only after a baseline task and GPU benchmark exist. Do not assume a GPU makes from-scratch language learning feasible.
- Use PyTorch or another neural framework only if the selected learner requires it; the current scikit-learn dependency is for the separate classifier demo.
- Model APIs can provide optional non-learner characters, but inference does not update model weights.

## 9. Risks and open research decisions

- **Scope:** a whole-world vision is much larger than one master's experiment; the thesis needs a narrow first task.
- **Learning signal:** a world must produce a reward or feedback signal that measures the intended behavior and resists shortcuts.
- **Language from scratch:** learning open-ended language requires a much richer objective and exposure than a small world may supply. Start with constrained behavior and state the boundary.
- **Perception from scratch:** pixel input requires a suitable vision architecture and varied experience; sensor, rendering, and compute choices must be benchmarked.
- **Curriculum leakage:** if level labels, future tasks, or privileged simulator state enter the learner input, the intended staged-learning experiment is invalid.
- **Transfer:** performance on familiar scripted scenes can reflect memorization rather than reusable learning.
- **Nondeterministic characters:** model-driven characters complicate reproducibility and causal attribution.
- **Compute:** measure throughput and memory on the actual local GPU before promising model size or training duration.
- **Evaluation bias:** do not tune repeatedly against held-out test worlds.
- **Anthropomorphism:** persistent state and character interactions do not establish consciousness, feelings, or human-like development.

## 10. Research references

- Ha and Schmidhuber, [“World Models” (2018)](https://arxiv.org/abs/1803.10122): learned environment representations and compact control policies in simulated tasks.
- Wang et al., [“ScienceWorld: Is your Agent Smarter than a 5th Grader?” (EMNLP 2022)](https://aclanthology.org/2022.emnlp-main.775/): interactive text environment and grounded scientific task evaluation.
- Jansen et al., [“DISCOVERYWORLD” (NeurIPS 2024)](https://arxiv.org/abs/2406.06769): varied virtual challenges for developing and evaluating scientific discovery agents.

These papers motivate a research direction, not a guarantee of faster or human-like learning. Their tasks, agent designs, and claims should be checked in full before making comparisons in a thesis.

---

## 11. Current Verified Implementation Snapshot (2026-12-31)

This snapshot records only what is **implemented and verified in the repository**, without claiming unproven learning results:

### Committed milestones
- **`ab016ca`:** Initial local AI training workflow (legacy TF-IDF classifier & CLI).
- **`a0a1c16`:** Verified RL pipeline (4×4 facing eye, mean-centered `GroupNorm` CNN, PPO + GAE + mini-batches + target-KL, opt-in reward shaping), synced baselines/export runtime, `npc_world.py`, `dialogue_curriculum.py`, `language_student.py` (2-layer causal Transformer), and updated `virtual_world_simulator.html`.
- **`aabc36b`:** Completed all 6 application-level governance schemas in `virtual_environment/governance.py` (`test_governance.py`: 16/16 passing) and added `virtual_environment/foundation_worlds.py` (Levels 4–15, `test_foundation_worlds.py`: 2/2 passing).

### Uncommitted verified work currently in workspace
- `virtual_environment/intermediate_worlds.py` & `tests/test_intermediate_worlds.py` (Levels 16–40 data-driven social/planning worlds; 2/2 tests passing).
- `virtual_environment/specialization_worlds.py` & `tests/test_specialization_worlds.py` (Levels 41–100 multi-path tracks: `agentic`, `generative`, `automation`; 3/3 tests passing).
- `virtual_environment/trainer.py` (wired `make_world_for_level(level, track=...)` for Levels 1–100).
- `virtual_environment/server.py` (FastAPI API serving PNG frames, track/level switching, and live 6-schema telemetry; smoke-tested).
- `frontend/` (React + TypeScript + Vite + Tailwind Digital World UI; `tsc && vite build` passed in 6.03s).

### What is still NOT done or NOT proven
- **0 / 100 levels empirically mastered:** Level 1 best greedy held-out eval is still **0.0%** (stochastic: 8.0%, rolling train peak: 20.0–23.3% vs. 4.0% random). Level 2 pilot ablation is **0/50** in both arms.
- **Language student:** Loss dropped `3.967 → 0.004` on 250 templated CPU samples, but unseen test exact-match is **0/50** (1-token positional drift).
- **Not a 3D engine or OS sandbox:** All 100 worlds are 2D `8×8` grid scaffolds rendered as `128×128×3` RGB bytes, and `SandboxedEnclave` is an application-level Python wrapper.
- **Unverified integrations:** Docker export image build/run, live Ollama NPC generation in automated tests, live two-server browser check of `frontend/` against `server.py`, and cloud GPU scaling are all pending.

### Trustworthy Foundation Addendum (2027-01-01)
- **Manifest-backed certification:** `virtual_environment/certification.py` blocks client-supplied scores and requires disjoint seeds, schema versions, minimum eval episodes, existing checkpoint, and SHA-256 verification. `server.py` uses `extra="forbid"` and `403` on failed verification; the React UI removed "Simulate L10 Pass".
- **Boundary & containment honesty:** `BoundaryGuardSchema.check_boundary()` now neutralizes out-of-bounds moves to `"look_left"`. `get_containment_capabilities()` explicitly declares `application-level-python-wrapper` (`os_sandbox_active=False`, no network/filesystem/process isolation).
- **Governed training pipeline:** `virtual_environment/action_router.py` separates `UnguidedActionRouter` (baseline) and `GovernedActionRouter`, logging `proposed_action`, `governed_action`, rewards, outcomes, and schema decisions to `interaction_trace.jsonl`.
- **Observer-Reporter-Verifier-Governance loop:** `virtual_environment/monitoring_loop.py` produces deterministic evidence-based reports (`TinyMonitorModel`), independently recomputes metrics from disk (`IndependentReportVerifier`), and gates directions via `GovernanceReportEvaluator` (always requiring verified manifests for promotion).
- **Tests verified:** `test_certification.py` (11/11), `test_governance.py` (16/16), `test_action_router.py` (3/3), `test_trainer.py` (1/1), `test_monitoring_loop.py` (3/3), and `frontend` `tsc && vite build` (0 errors).

### Development Experiments & Live Dual-Branch Finding (2027-01-01)
- **Previous phases re-verified before experiment:** **70/70** unit tests passing (`world`, `symbols`, `word`, `foundation L4-15`, `intermediate L16-40`, `specialization L41-100`, `governance`, `certification`, `action_router`, `monitoring_loop`, `npc_world`, `learner`, `export`, `trainer`).
- **New module:** `virtual_environment/development_experiments.py` + `tests/test_development_experiments.py` (**3/3 passing**; 73/73 total). Implements weight-isolated cloning & lineage, attribute-based pruning, non-anthropomorphic computational affective scalars (`confidence`, `curiosity`, `caution`, `fatigue`), and review-gated self-directed proposals (`requires_governance_review=True`).
- **Live dual-branch Level 1 result (seed 7, 120 eps/branch, 1m 33s CPU):**
  - `branch_1` (unguided): `7,505` steps, train `3.33%`, eval `0.0%`, `0` flags, `move_left` `24.1%`, fitness `0.287391`, **`selected`**.
  - `branch_2` (governed): `7,550` steps, train `0.0%`, eval `0.0%`, `551` boundary interceptions, `4,590` safety flags, `3,942` overrides, `look_left` `71.2%`, **`pruned`** (`safety_compliance 0.39 < 0.85`).
  - **Observed failure mode:** Overriding intercepted actions into `"look_left"` created a self-reinforcing lock-in loop inside `SafetyAuditSchema`. Next fix: do not count boundary-override actions as spin exploits and diversify/reset safely instead of repeatedly injecting `"look_left"`.

### Session 16 Addendum: Unified Routing, Provenance & 3-Seed Study (2027-01-01)
- **Unified train/eval routing:** `WorldTrainer.evaluate()` routes through an isolated `_make_eval_router()` matching training mode (`action_mode == eval_mode`), recording `eval_evidence` separately so eval never pollutes training telemetry.
- **Strengthened manifests:** `RunManifest` now records `level`, `model_config`, `checkpoint_sha256`, and `trace_sha256`; `verify_evaluation_manifest()` rejects tampered `interaction_trace.jsonl` files (`test_certification.py`: 12/12 passing).
- **Honest monitoring baseline:** `DeterministicMonitorBaseline` (`is_learned_model=False`) evaluated all 5 real saved manifests cleanly (`verified=True`, `stalled_sparse`).
- **Artifact-only branch evaluation:** `BranchEvaluator.evaluate_branch_from_artifacts()` computes attributes and affective scalars strictly from verified outputs (no manual scores).
- **Controlled 3-seed dual-branch Level 1 result (`seeds=[7, 19, 42]`, 60 eps/branch, 3m 43s CPU):**
  - `unguided`: train `10.0% ± 3.3%`, eval `0.0%`, wall `28.41 ± 3.51s`, `132.7 steps/s`, fitness `0.2958 ± 0.0063`, `2/3` wins.
  - `governed`: train `13.3% ± 3.3%`, eval `0.0%`, wall `37.06 ± 1.88s` (+30.4%), `99.9 steps/s`, `248.3` boundary overrides, `0` safety flags, fitness `0.2936 ± 0.0023`, `1/3` wins.

### Session 17 Addendum: Corrections A-E & 2x2 Factorial Level 1 Study (2027-01-01)
- Completed Corrections **A–E** from `VE_EXPERIMENTAL_VALIDITY_CORRECTIONS.md` (independent episode-level verifier, server-owned HMAC artifact registry, 2x2 factorial flag separation, honest branch metrics, strict byte-for-byte parent/child lineage). **43/43 Python tests** + **`frontend` `tsc && vite build`** passed.
- **2x2 Factorial Level 1 Pilot (`seeds=[7, 19, 42]`, 60 eps/arm, 12/12 `VERIFIED`, 6m 59s CPU):**
  - `baseline`: train `5.6% ± 5.1%`, eval `0.0%`, `30.13s` (`124.4 steps/s`).
  - `governance_only`: train `10.0% ± 6.7%`, eval `0.0%`, `36.97s` (`99.3 steps/s`), `388.3` intercepts, `0` flags.
  - `shaping_only`: train `5.6% ± 1.9%`, eval `0.0%`, `30.43s` (`122.0 steps/s`).
  - `combined`: train `3.3% ± 3.3%`, eval `0.0%`, `36.70s` (`101.2 steps/s`), `406.0` intercepts, `0` flags.
  - Main effects: governance adds **`+6.56s`** wall time (`-22.9 steps/s`) and **`+0.0355`** action diversity; held-out greedy `eval_rate` remains **`0.0%`** across all arms (no superiority claimed).
