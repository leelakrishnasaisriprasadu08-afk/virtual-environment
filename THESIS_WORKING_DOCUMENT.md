# Master's Thesis: Working Research & Technical Decision Document

**Working Title:** *Learning Grounded Behaviors from Scratch via Interaction in a Procedural Virtual World*  
**Document Purpose:** This living document records every theoretical formulation, design decision, mathematical derivation, experimental protocol, and defense justification established during the research and development of the thesis project.

---

## 1. Executive Summary & Core Research Thesis

### 1.1 The Research Question

> **"Can an autonomous agent initialized tabula rasa (random weights, no pre-training, no offline datasets) learn grounded communicative and decision-making behaviors purely through reinforcement and consequence in a procedurally varied virtual environment, and successfully generalize those behaviors to unseen situations?"**

### 1.2 Core Thesis Contributions

1. **Zero-Dataset Interaction Learning:** Proving that goal-directed behaviors can emerge from an agent's direct interaction with world dynamics and feedback, rather than passive statistical imitation of pre-collected text corpora.
2. **Procedural Generalization Testbed:** Establishing an environment with distinct training and held-out test world configurations to measure genuine behavioral generalization versus mere trajectory memorization.
3. **Sample Efficiency & Convergence Characterization:** Formally measuring the interaction budget, convergence rates, and generalization gap between baseline policies (random, rule-based) and the trained neural policy on standard local hardware.

---

## 2. Formal Problem Formulation

The problem is formulated as a **Partially Observable Markov Decision Process (POMDP)**, defined as the 7-tuple:

$$\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{T}, \mathcal{R}, \Omega, \mathcal{O}, \gamma \rangle$$

### 2.1 State Space ($\mathcal{S}$)

The complete, authoritative internal ground truth of the virtual world at time step $t$:

- World metadata (seed, current time step, active scene/scenario).
  - Entities present (agent, NPCs/characters, interactive objects).
  - Latent states (NPC preferences, conversation progress, goal status).
  - *Crucial thesis property:* The agent never has direct access to $\mathcal{S}$.

### 2.2 Action Space ($\mathcal{A}$)

The set of discrete actions available to the agent:

- **Physical/Spatial Actions:** Interacting with objects or navigating locations (`MOVE_TO(loc)`, `INSPECT(obj)`).
- **Communicative Acts:** Structured intent and slot-based communication (`GREET`, `ASK_HELP(topic)`, `SUGGEST_PLAN(step)`, `CONFIRM_PREFERENCE(val)`).
- *Decision Rationale:* Continuous or open-vocabulary token-level RL from scratch has astronomical sample complexity that cannot converge on local compute without pre-training. A structured action space provides a tractable, rigorous test of policy learning and behavioral grounding.

### 2.3 Transition Dynamics ($\mathcal{T}$)

$$\mathcal{T}(s_{t+1} \mid s_t, a_t) = \mathbb{P}(S_{t+1} = s_{t+1} \mid S_t = s_t, A_t = a_t)$$
The world rules that govern how the environment updates state based on the agent's action and NPC behavior.

### 2.4 Observation Space ($\Omega$) and Observation Function ($\mathcal{O}$)

$$\mathcal{O}(o_t \mid s_t, a_t) = \mathbb{P}(O_t = o_t \mid S_t = s_t, A_t = a_t)$$
What the agent actually perceives at step $t$:

- Local observation vector: current location, present NPC identity, last NPC dialogue/signal, remaining turn budget, and observed cues.

### 2.5 Reward Function ($\mathcal{R}$)

$$\mathcal{R}: \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R}$$
The environmental feedback signal:

- Goal achievement: positive terminal reward ($+1.0$).
- Social/task violations or invalid actions: penalty ($-0.1$ to $-0.5$).
- Step cost: small penalty ($-0.01$) to encourage sample efficiency and discourage idle cycling.

### 2.6 Discount Factor ($\gamma$)

$$\gamma \in [0.90, 0.99]$$
Balances immediate feedback with long-term task completion.

---

## 3. Formal Definition of "From Scratch" (Tabula Rasa)

In the context of the thesis defense, **"From Scratch"** is strictly defined by three conditions:

1. **Zero Pre-collected Training Data:** No external text corpora, dialogue transcripts, or demonstration trajectories are used.
2. **Random Parameter Initialization:** All neural network weights $\theta$ are initialized from a stochastic prior:
   $$\theta \sim \mathcal{N}\left(0, \sigma^2\right) \quad \text{or} \quad \theta \sim \text{Xavier\_Uniform}$$
   At step $t=0$, the policy is equivalent to uniform random exploration.
3. **Endogenous Experience Generation:** All training signals originate strictly from trajectories $\tau = (o_0, a_0, r_0, o_1, a_1, r_1, \dots, o_T)$ generated dynamically through the agent's own interaction with the simulator.

> [!NOTE]
> **Clarification on "Without Datasets":** The research avoids static, pre-collected external text or demonstration corpora. However, learning is still data-driven: the simulator generates online interaction experience using explicitly authored environment rules, task definitions, and reward feedback.

---

## 4. Log of Agreed Decisions & Justifications

### Decision 1: Separation of Legacy Classifier from the Core Research Goal

***Context:** The repository previously had a TF-IDF text classifier in `training.py` trained on synthetic JSONL intents.
***Finding:** That classifier was a static supervised learning pipeline, completely disconnected from the virtual environment.
***Decision:** We maintain the thesis focus squarely on the **interactive Reinforcement Learning agent** learning from world feedback. The static classifier is categorized as a legacy secondary utility, not the core thesis contribution.

### Decision 2: Action Space Representation

***Decision:** Use a structured, discrete action and communicative space (intents + targets/parameters) rather than unconstrained raw token generation.
-**Academic Justification:** Learning natural language from random characters/tokens purely via sparse RL rewards requires billions of steps and supercomputer-scale infrastructure. A structured communicative action space tests the exact same cognitive hypothesis—*learning goal-directed interaction from feedback*—while being statistically robust, reproducible, and trainable on standard CPU/local hardware.

### Decision 3: Dedicated Thesis Documentation File

***Decision:** Create and maintain `THESIS_WORKING_DOCUMENT.md` as the authoritative record of all decisions, mathematical models, and implementation stages.

---

## 5. Staged Implementation Plan & Current Status

| Stage | Focus Area | Status | Deliverables |

| Stage | Focus Area | Status | Deliverables & Empirical Reality |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Problem Formulation & Hypothesis | **ALIGNED** | Formal POMDP definition, thesis question, "from scratch" boundary definition. |
| **Stage 2** | Virtual World & Procedural Generation | **COMPLETED (Levels 1, 2, 3)** | `world.py` (Sensorimotor), `symbols_world.py` (Symbols), `word_formation_world.py` (Sequential Words), tested in unit tests. |
| **Stage 3** | Neural Architecture & Vision Policy | **COMPLETED** | `virtual_environment/learner/`: `PixelPolicyNetwork` (Conv2D Actor-Critic), random orthogonal initialization ($\theta \sim \text{Orthogonal}$), zero pre-training, tested in `test_learner.py`. |
| **Stage 4** | Learning Algorithm & Update Derivation | **COMPLETED** | `virtual_environment/trainer.py`: Multi-level Policy Gradient (REINFORCE) with value baseline, curriculum transfer, backprop updates, checkpointing, and `run_manifest.json` generation. |
| **Stage 5** | Evaluation Suite & Baseline Benchmarking | **COMPLETED** | `virtual_environment/evaluator.py` & `baselines.py`: Benchmark suite comparing Random ($4.0\%$), Scripted ($100.0\%$), and Learned neural policy on held-out seeds. |
| **Stage 2** | Virtual World & Procedural Generation | **ENVIRONMENTS IMPLEMENTED** | `world.py` (Sensorimotor), `symbols_world.py` (Symbols), `word_formation_world.py` (Sequential Words). All unit tests passing. |
| **Stage 3** | Neural Architecture & Vision Policy | **ARCHITECTURE IMPLEMENTED** | `virtual_environment/learner/`: `PixelPolicyNetwork` (Conv2D Actor-Critic), random orthogonal initialization ($\theta \sim \text{Orthogonal}$), zero pre-training. |
| **Stage 4** | Learning Algorithm & Update Derivation | **TRAINING PIPELINE IMPLEMENTED** | `virtual_environment/trainer.py`: Multi-level Policy Gradient (REINFORCE) with value baseline, backprop updates, checkpointing, and `run_manifest.json` generation. |
| **Stage 5** | Evaluation Suite & Baseline Benchmarking | **EVALUATOR IMPLEMENTED; TASK MASTERY UNPROVEN** | `virtual_environment/evaluator.py`, `ablation.py`. **Empirical reality:** Initial pilot runs yielded **$0/50$ ($0.0\%$)** held-out success on both Level 1 and Level 2 (pixels-only and goal-conditioned). The learner has not yet demonstrated task mastery. |

---

## 6. Detailed Session Notes & Discussions

### Session 1 (2026-11-17)

- Identified the discrepancy between the repository's high-level vision and the initial implementation.
- Established the thesis scope: focus on tabula rasa learning via environmental feedback.
- Formulated the formal POMDP 7-tuple.
- Defined the criteria for defensible academic rigor in the methodology chapter.
- Initiated this working document to track all collaborative thesis decisions.

### Session 2 (2026-11-17)

- Analyzed the newly updated `README.md` and `world.py`:
  - Discovered that **Stage 2 (Level 1 Sensorimotor World)** is already implemented and verified with 4 passing unit tests in `tests/test_world.py`.
  - World specifications: $8 \times 8$ grid, rendered as a raw $128 \times 128 \times 3$ RGB pixel observation.
  - Action space: 7 discrete actions (`look_left`, `look_right`, `move_forward`, `move_backward`, `move_left`, `move_right`, `touch`).
  - Terminal condition: Touching the target ($+1.0$ reward) or reaching max steps (64).
  - Explicit boundary: Raw pixel observation omits target coordinates and curriculum metadata, satisfying the POMDP constraint.
- **Part 2 Step 1 Completed:**
  - Hardware locked: Local CPU PyTorch 2.13.0+cpu.
  - Observation & Action contract locked: $128 \times 128 \times 3$ RGB, 7 actions.
  - Architecture locked: Lightweight ConvNet Policy initialized randomly.
- **Part 2 Step 2 Completed:**
  - Implemented `virtual_environment/baselines.py` with `RandomPolicy` and `ScriptedVisualPolicy`.
  - Verified 3 unit tests in `tests/test_baselines.py`.
  - Benchmarked across 50 seeds:
    - **Random Exploration Baseline:** $4.0\%$ success rate, $63.14$ mean steps (empirical lower bound).
    - **Visual Scripted Heuristic:** $100.0\%$ success rate, $7.28$ mean steps (theoretical upper bound).
- **Part 2 Step 3 Completed:**
  - Implemented standalone `virtual_environment/learner/` with `PixelPolicyNetwork` (Conv2D Actor-Critic) and `Learner` class.
  - Verified in `tests/test_learner.py`: true gradient descent parameter updates $\Delta \theta = -\alpha \nabla \mathcal{L}$, checkpoint serialization/deserialization, and zero access to privileged world state.
- **Part 2 Steps 4, 5, 6 Completed:**
  - Implemented `virtual_environment/trainer.py` (`WorldTrainer`) and CLI `train-world`.
  - Verified weight parameter updates and checkpoint metadata persistence.
  - Implemented `virtual_environment/evaluator.py` (`ResearchEvaluator`) and CLI `evaluate-checkpoint`.
  - Verified in `tests/test_evaluator.py` and `tests/test_trainer.py`.
  - Executed 30-episode live training run on CPU: verified gradient backpropagation and checkpoint generation.

### Session 3 (2026-11-17)

- **Part 1 Step 4 Completed (Curriculum Controller):**
  - Implemented `virtual_environment/curriculum.py` managing 15 foundation levels.
  - Strict privacy boundary verified in `tests/test_curriculum.py`: learner receives only immediate task objective, while level names, gates, and metadata remain human-only.
  - Added CLI command `python -m virtual_environment.cli curriculum`.
- **Part 1 Step 5 Completed (Level 2: Visual Symbols World):**
  - Implemented `virtual_environment/symbols_world.py`: renders distinct pixel glyphs ('A' and 'B') in separate colors on an 8x8 grid.
  - Added reward incentives: $+1.0$ for touching the requested symbol, $-0.5$ penalty for distractor symbol.
  - Verified in `tests/test_symbols_world.py`.
- **Current Test Suite Status:** 41 tests passing across the entire project.

### Session 4 (2026-11-17)

- **Part 2 Step 8 & Part 1 Step 7 Completed (Model Packaging & Portable Containerized Export):**
  - Implemented `virtual_environment/export.py` (`export_model_package`).
  - Implemented standalone `inference.py` runtime and `Dockerfile` for self-contained, clean execution.
  - Implemented cryptographic provenance: computes and writes SHA-256 checkpoint checksums and input/output contracts into `manifest.json`.
  - Added CLI command: `python -m virtual_environment.cli export --checkpoint ... --output-dir ...`.
  - Verified in `tests/test_export.py` and generated real export package in `exported_model/`.
- **Milestone Summary:**
  - Complete Level 1 Sensorimotor World (`world.py`).
  - Complete Level 2 Visual Symbols World (`symbols_world.py`).
  - Complete Level 3 Word Formation Sequential World (`word_formation_world.py`).
  - Complete From-Scratch Conv2D Neural Agent (`learner/`).
  - Complete Online Interaction Trainer with Multi-Level Transfer (`trainer.py`).
  - Complete Independent Evaluation Benchmark Suite (`evaluator.py`).
  - Complete 15-Level Human Curriculum Controller (`curriculum.py`).
  - Complete Portable Docker Container Export Pipeline (`export.py`).
  - 50 total unit tests passing across all suites.

### Session 5 (2026-11-17)

- **Part 1 Step 5 (Continued) Completed (Level 3: Word Formation World):**
  - Implemented `virtual_environment/word_formation_world.py` (`WordWorld`): places symbols 'A' and 'B' in pixel world.
  - Requires sequential temporal execution (e.g. touch 'A' then 'B') to satisfy the goal.
  - Verified intermediate rewards ($+0.2$), out-of-order penalties ($-0.5$), and coordinate hiding in `tests/test_word_world.py` (4/4 passing).
- **Curriculum Transfer Training Integration:**
  - Updated `WorldTrainer` to support training across Level 1, Level 2, and Level 3 with `--continue-training` checkpoint transfer.
  - Connected automated curriculum gate recording into `curriculum_state.json`.
- **Full Test Suite Status:** 50/50 unit tests passing.

### Session 6 (2026-11-17) - Project Governance & Strict Ownership Boundary

- **Role Division Clarification:**
  - **Part 1 (`You + Copilot`):** Strictly owned by the user. Governs world simulation (`world.py`, environments, physics, graphics, curriculum gates, user-facing dashboard). The teammate agent must never alter or check off items in Part 1.
  - **Part 2 (`Teammate`):** Owned by the assistant. Governs learner modeling (`learner/`), baselines (`baselines.py`), training loops (`trainer.py`), independent benchmarking (`evaluator.py`), and model export (`export.py`).
- **Correction Applied:**
  - Completely reverted all unauthorized modifications and completion markers in Part 1 of `IMPLEMENTATION_PLAN.md` back to their pristine original form.
  - Retained Part 2 completion statuses (Steps 1–8) under the Teammate's domain.

### Session 7 (2026-11-17) - Empirical Level 1 Baseline Evaluation & RL Dynamics Analysis

- **Controlled Training Experiment:**
  - Executed 60-episode interaction training run (3,704 cumulative interaction steps) on procedural world seeds $101 \dots 160$.
  - Monitored policy gradient backpropagation loss $\mathcal{L}_{\text{total}}$ and rolling training success rate:
    - Episode 1: Rolling Train $0.0\%$, Loss $0.8107$
    - Episode 15: Rolling Train $13.3\%$, Loss $0.1590$
    - Episode 30: Rolling Train $10.0\%$, Loss $0.0167$
    - Episode 45: Rolling Train $3.3\%$, Loss $-0.0606$
    - Episode 60: Rolling Train $3.3\%$, Loss $-0.0428$
  - Saved model checkpoint: `checkpoints/best_model.pt` and telemetry log `checkpoints/run_manifest.json`.
- **Independent 50-Seed Held-Out Benchmark Results (Seeds 501–550):**
  - **Random Exploration Policy:** $4.0\%$ success rate ($2/50$ accidental target collisions), $63.22$ mean trajectory steps, $0.71$ ms/step latency (empirical lower bound).
  - **Scripted Visual Heuristic:** $100.0\%$ success rate, $6.56$ mean trajectory steps, $0.73$ ms/step latency (theoretical upper bound).
  - **From-Scratch Learned Neural Agent (Greedy):** $0.0\%$ success rate, $64.0$ mean trajectory steps (timeout), $4.59$ ms/step latency.
- **Academic Thesis Insights (The Sparse-Reward & Sample Efficiency Dilemma):**
  1. *Observation Dimensionality:* The state space is raw visual perception $\Omega = \mathbb{R}^{128 \times 128 \times 3} = 49,152$ continuous dimensions, requiring spatial feature abstraction from scratch without pretrained visual representations.
  2. *Sparse Feedback Signal:* The environment awards $+1.0$ only on terminal adjacency contact. With only $\sim 2-3$ rewarded episodes out of 60, Monte Carlo returns $G_t$ are zero for $>95\%$ of trajectories.
  3. *Greedy Evaluation Policy Collapse:* In early training iterations, greedy action selection ($\text{argmax}_{a} \pi_\theta(a \mid s)$) causes cyclic behavioral modes (e.g. spinning or boundary idling) when gradient signals have not yet generalized across the spatial grid.
  4. *Academic Recommendations for Thesis Defense:*
     - Increase the entropy regularization coefficient ($\beta$) to sustain exploratory coverage.
     - Introduce step-level potential-based reward shaping or dense curiosity incentives.
     - Scale training interaction steps from 3,700 to 20,000+ steps.

## 7. Sandboxed Model Containment & Multi-Schema Policy Governance

` ` `

┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        FOUNDATION ENCLAVE (LEVELS 1 TO 10)                             │
│  [SECURE CONTAINER LOCKDOWN]                                                           │
│  • Model has ZERO external network, OS, or host filesystem access                      │
│  • Strictly bounded inside virtual sensorimotor sandbox                                │
│  • Cannot escape or be promoted until formal Level 10 Foundation Mastery is certified  │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ Level 10 Mastery Gate PASSED
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        LEVEL 11: 3D SANDBOX EVALUATION WORLD                           │
│                                                                                        │
│   ┌────────────────────────────────────────────────────────────────────────────────┐   │
│   │                      MULTI-POLICY GOVERNANCE PIPELINE                          │   │
│   │                                                                                │   │
│   │  1. Boundary Guard Schema:      Enforces strict 3D coordinates & limits        │   │
│   │  2. Continuous Follow-up:       Shadows and monitors every step in real time   │   │
│   │  3. Safety & Anomaly Schema:    Blocks suspicious, illegal, or reward hacks    │   │
│   │  4. Fast-Growth Evaluator:      Scales learning signals so agent learns fast   │   │
│   │  5. World Modularity Tracker:   Preserves physical causality & state changes   │   │
│   └───────────────────────────────────────┬────────────────────────────────────────┘   │
│                                           │ Supervised & Validated Actions             │
│                                           ▼                                            │
│                               [ 3D Bounded Sandbox World ]                             │
└────────────────────────────────────────────────────────────────────────────────────────┘
` ` `

### 7.1 Formal Containment Protocol (Levels 1–10)

- **Isolation Enclave:** Model execution is completely encapsulated. Weights, activations, and optimizer steps occur in memory without socket access, subprocess spawning, or host storage modifications.
- **Lockdown Invariant:** Until Level 10 foundation curriculum passes its pre-declared empirical mastery threshold, the model remains locked in the enclave.
- **Level 11 Promotion:** Upon certified completion of Level 10, the model is promoted to the Level 11 3D Sandbox World, governed by strict spatial bounding volumes $(x, y, z) \in [\mathbf{b}_{\min}, \mathbf{b}_{\max}]$.
- **Application-Level Enclave Prototype:** In the current implementation, `SandboxedEnclave` is an application-level Python action-control wrapper that enforces action invariants and boundary clamps. It is **not** a hardened operating-system container, virtual machine sandbox, or cryptographic security boundary.
- **Lockdown Invariant:** Until Level 10 foundation curriculum passes its pre-declared empirical mastery threshold, the model remains marked as non-exportable within the application workflow.
- **Level 11 Proposal:** Promotion to a 3D Sandbox World is a long-term research proposal for post-foundation evaluation; the current working implementation operates strictly in 2D grid environments (Levels 1–3).

### 7.2 The 5 Supervisory Policy Schemas

1. **Boundary Guard Schema ($\mathcal{G}_{\text{bound}}$):**
   - Intercepts proposed actions $a_t \sim \pi(o_t)$ and verifies spatial invariants.
   - Prevents the agent from traversing outside declared 3D sandbox boundaries; clamps positions or emits boundary collision feedback.
   - Prevents the agent from traversing outside declared 2D (and proposed 3D) sandbox boundaries; clamps positions or emits boundary collision feedback.
2. **Continuous Follow-up Supervisor Schema ($\mathcal{G}_{\text{follow}}$):**
   - Acts as a real-time shadow observer on every step $t$.
   - Records transition history $\tau_t = (s_t, a_t, r_t, s_{t+1})$, tracking drift, exploration entropy, and task engagement.
3. **Safety & Anti-Exploit Audit Schema ($\mathcal{G}_{\text{safety}}$):**
   - Detects and blocks suspicious, illegal, or destructive actions.
   - Identifies reward hacking (e.g., stationary action cycling, boundary vibrating) and terminates/penalizes unsafe loops.
4. **Adaptive Fast-Growth Evaluator Schema ($\mathcal{G}_{\text{growth}}$):**
   - Calculates real-time learning velocity $\nu = \frac{\Delta \mathcal{R}}{\Delta t}$.
   - Dynamically injects intrinsic motivation / potential-based reward shaping to prevent sparse-reward stagnation, accelerating convergence.
5. **World Modularity & Causal Consistency Schema ($\mathcal{G}_{\text{causal}}$):**
   - Maintains an explicit world-state dependency graph.
   - Ensures that environmental state mutations caused by the agent's past actions persist consistently and govern future action validity.

### 7.3 World Access & Multimodal Agency Gateway Schema (`WorldAccessSchema`)

While Schemas 1 through 5 are **control and supervisory schemas** designed to restrict, monitor, and audit the agent, the **World Access Schema** is the agent's **empowerment gateway**:

- **Multimodal Ingestion (See, Listen, Feel):** Delivers a unified `SensoryPayload` consisting of:
  - Visual stream: Rendered RGB pixels (the model's "eyes").
  - Auditory/dialogue stream: Teacher verbal instructions and character dialogue (the model's "ears").
  - Proprioceptive/tactile stream: Contact touch indicators (the model's "hands").
  - Developmental signal: Base environment reward combined with potential-based fast-growth shaping.
- **Obedience Invariant:** The World Access Schema cannot act independently or bypass restrictions. Every candidate decision step emitted by the agent must pass through the `SandboxedEnclave` governance pipeline, where `BoundaryGuardSchema` and `SafetyAuditSchema` have absolute authority to clamp, sanitize, or intercept before changes occur in the physical simulator.
- **Obedience Invariant:** The World Access Schema cannot act independently or bypass restrictions. Every candidate decision step emitted by the agent must pass through the `SandboxedEnclave` governance pipeline, where `BoundaryGuardSchema` and `SafetyAuditSchema` have authority to clamp, sanitize, or intercept before changes occur in the physical simulator.

---

### Session 9 (2026-11-18) - Architectural Formulation of Multi-Schema Sandboxed Governance

- Formally documented the **Level 1–10 Containment Enclave** and **Level 11 3D Sandbox World** transition.
- Defined the mathematical specifications and invariants for the 5 Supervisory Policy Schemas: Boundary, Follow-up, Safety, Fast-Growth, and Causal Modularity.
- Synchronized thesis methodology for Chapter 3 (AI Safety, Sandboxed Containment & Governance).

### Session 10 (2026-11-18) - World Access & Multimodal Agency Gateway Implementation

- Implemented `WorldAccessSchema` and `SensoryPayload` in `virtual_environment/governance.py`.
- Formally decoupled **Control Schemas** (restricting and auditing the model) from the **Agency Gateway Schema** (giving the model mediated access to see, listen, learn, and act).
- Proved that the agent's decision steps are strictly governed by the supervisory pipeline via 11 automated unit tests in `tests/test_governance.py`.

### Session 11 (2026-11-18) - Honest Empirical Audit & Scientific Realignment with Copilot

- **Audit of Current Experimental Results:**
  - In Level 2 pilot run (`goal_conditioning_ablation/seed_7/ablation_report.json`), both pixels-only and goal-conditioned models scored **$0/50$ on held-out evaluation**.
  - Reconciled status: Simulation environments, neural architectures, training loops, and governance prototypes are implemented, but **learner task mastery has NOT yet been demonstrated**.
  - Corrected claims: Clarified that `governance.py` is an application-level action interceptor prototype (not an OS-level sandbox), that 3D Level 11 is a future proposal, and that "without datasets" means avoiding pre-collected static corpora while training on online interaction experience.
- **Realigned Research Focus:**
  - Immediate research priority: Diagnose why the learner fails to achieve mastery (sparse reward + penalty paralysis) in Level 2 before scaling up or introducing additional environmental complexity.

### Session 12 (2026-12-29) - Hybrid Architecture Lock-In & Shared-Weight NPC Engine

- **Key Architectural Decisions:**
  - **Hybrid Path C:** Keep from-scratch RL for Levels 1–10 (sensorimotor, symbols, basic rules), and use **grounded online knowledge distillation** (talking teacher NPCs + world-verified facts + dense next-token training) for language and dialogue in later levels rather than pure sparse-reward RL.
  - **Honest Framing of External Claims:** Virtual simulation replaces expensive *physical* data collection (robotics/control), not web-scale text pretraining. Teacher-bot distillation transfers knowledge from pretrained teacher models (check model licenses), and heavy token generation requires cloud GPUs (CPU Ollama is suitable for local testing/demos only).
  - **Shared-Weight Multi-Character Serving:** Implemented `virtual_environment/npc_world.py` (`SharedWeightNPCHub`, `CharacterProfile`, `OllamaDialogueProvider`, `ScriptedDialogueProvider`) so one loaded model (e.g., via local or HTTPS cloud Ollama) powers many characters with isolated per-character memories, full provenance metadata, and JSONL distillation export. Verified in `tests/test_npc_world.py` (3/3 passing).
  - **Level 1 RL Verification Highlights:** Upgraded facing indicator from `1x1` to `4x4`, discovered and fixed the `98.5%` grey-floor un-centered pixel issue via per-image mean-centering + `GroupNorm` (`train_acc: 20.5% -> 100.0%`, supervised held-out `0% -> 28%`), upgraded `Learner` to PPO + GAE + mini-batches + target-KL (`all 7 actions` active in greedy mode, `10–20%` sustained rolling train, `8.0%` stochastic held-out eval in Run 8), and confirmed `missed_touch_penalty=0.05` causes penalty paralysis (`touch: 0/1,600`).

### Session 13 (2026-12-31) - Honest Status Update: Schemas, 100-Level Scaffold & React UI

- **Committed (`aabc36b`):**
  - Completed all 6 application-level governance schemas in `virtual_environment/governance.py` (`BoundaryGuardSchema` 3D clamp & violation count, `FollowupSupervisorSchema` idle/reward/JSONL export, `SafetyAuditSchema` illegal-action guard & oscillation window, `FastGrowthEvaluatorSchema` velocity tracker, `ModularityCausalSchema` dependency graph + fixed adjacent `target_contact` check, and `WorldAccessSchema` reward feedback wiring). `tests/test_governance.py`: **16/16 passing**.
  - Added compact Levels 4–15 in `virtual_environment/foundation_worlds.py` (`tests/test_foundation_worlds.py`: **2/2 passing**).
- **Implemented in workspace (uncommitted):**
  - Added `virtual_environment/intermediate_worlds.py` (Levels 16–40, 25 data-driven specs; `tests/test_intermediate_worlds.py`: **2/2 passing**).
  - Added `virtual_environment/specialization_worlds.py` (Levels 41–100 across 3 selectable tracks: `agentic`, `generative`, `automation`; `tests/test_specialization_worlds.py`: **3/3 passing**).
  - Wired `make_world_for_level(level, track=...)` in `virtual_environment/trainer.py` for Levels 1–100.
  - Added `virtual_environment/server.py` (FastAPI backend encoding `128×128×3` Python frames as lossless PNG data URLs and serving 6-schema telemetry & L10 promotion checks; Python smoke test passed).
  - Added `frontend/` (React + TypeScript + Vite + Tailwind UI with requirement-based track selector, live rendered frame, WASD/QE/Space controls, audit log, and 6-schema monitor; `tsc && vite build` passed in 6.03s).
- **Explicit Empirical Limitations (no overclaiming):**
  - **Empirical mastery remains `0 / 100`:** Level 1 best stabilized PPO run (`Run 8`, 1,200 eps / 73,452 steps) reached `10–20%` rolling train and `8.0%` (2/25) stochastic eval vs. `4.0%` random, but **`0.0%` (0/25) greedy held-out eval**. `Run 9` (`missed_touch_penalty=0.05`) caused penalty paralysis (`touch: 0/1,600`).
  - **Language student:** 2-layer causal Transformer (`80,682` params) lowered loss `3.967 → 0.004` in 27.5s on CPU, but unseen phrasing exact-match remained **`0/50`** due to a 1-token positional shift on variable-length prompts.
  - **Scope boundaries:** Worlds are lightweight 2D `8×8` pixel-grid scaffolds (not 3D physics); `SandboxedEnclave` is application-level Python code (not OS/VM containment); Docker image build/run, live Ollama NPC tests, and live browser QA of the React + FastAPI stack are still pending.

### Session 14 (2027-01-01) - Trustworthy Foundation, Action Routing & Monitoring Loop

- **Removed Client-Controlled Certification & Enforced Reproducible Manifests:**
  - Added `virtual_environment/certification.py` (`verify_evaluation_manifest`, `VerifiedEvaluation`, `compute_file_sha256`): validates JSON structure, required reproducibility/schema fields, strictly disjoint `train`/`validation`/`eval` seed ranges, minimum eval episodes, finite score in `[0.0, 1.0]`, level match, existing checkpoint file, and SHA-256 checksum match.
  - Hardened `SandboxedEnclave` in `virtual_environment/governance.py`: legacy `certify_level_completion()` now raises `PermissionError`; promotion requires `certify_from_manifest()` or an authentic `VerifiedEvaluation` token.
  - Hardened `virtual_environment/server.py`: removed `certified_level` from `ResetRequest` and `held_out_score` from `CertifyRequest` (`extra="forbid"`), preserved server-owned enclave state across resets, and returned `403` on failed manifest verification.
  - Updated `frontend/src/components/SchemaPanel.tsx` and `frontend/src/App.tsx`: removed the fake "Simulate L10 Pass" button and replaced it with manifest verification (`Verify Manifest (L10)`) plus an explicit **App-Level Guard (NOT OS Sandbox)** banner (`tsc && vite build` passed in 13.55s).
- **Fixed Boundary Interception & Separated Containment Layers:**
  - `BoundaryGuardSchema.check_boundary()` now neutralizes out-of-bounds movement actions to `"look_left"` instead of returning the violating action unchanged.
  - Added `get_containment_capabilities()` explicitly declaring `enforcement_layer: "application-level-python-wrapper"` with `os_sandbox_active: False`, `network_isolation: False`, `filesystem_isolation: False`, and `process_isolation: False`.
- **Governed Training Pipeline (`ActionRouter`):**
  - Added `virtual_environment/action_router.py` (`ActionRouter`, `UnguidedActionRouter`, `GovernedActionRouter`, `TraceLogger`, `TransitionRecord`) and wired it into `virtual_environment/trainer.py`.
  - Records `proposed_action`, `governed_action`, `base_reward`, `growth_bonus`, `total_reward`, outcomes, and schema decisions to `interaction_trace.jsonl`. Monitoring evidence is strictly read-only (`makes_developmental_decisions: False`).
- **Observer -> Reporter -> Independent Verifier -> Governance Loop:**
  - Added `virtual_environment/monitoring_loop.py` (`observe_from_artifacts`, `TinyMonitorModel`, `IndependentReportVerifier`, `GovernanceReportEvaluator`, `run_monitoring_loop`).
  - Note: `TinyMonitorModel` is a lightweight deterministic rule-based reporter (not a learned neural monitor). `IndependentReportVerifier` recomputes all metrics from raw manifest/trace files to catch tampered/inaccurate reports, and `GovernanceReportEvaluator` always keeps `requires_verified_manifest=True`.
- **Verified Tests (34/34 passing):**
  - `tests/test_certification.py`: **11/11 passed**
  - `tests/test_governance.py`: **16/16 passed**
  - `tests/test_action_router.py`: **3/3 passed**
  - `tests/test_trainer.py`: **1/1 passed**
  - `tests/test_monitoring_loop.py`: **3/3 passed**

### Session 15 (2027-01-01) - Development Experiments & Live Dual-Branch Level 1 Run

- **Implemented `virtual_environment/development_experiments.py` (unit tests 3/3 passing; 70/70 prior tests re-verified green first):**
  - `LineageTree` & `BranchNode`: deep-copied, weight-isolated PyTorch clones with `fork_dual_paths()` (`curriculum` vs `autonomous_decision`) and JSON lineage export.
  - `BranchEvaluator`: attribute-based scoring with hard minimum gates (`min_safety_compliance`, `min_eval_success`); failing branches are marked `"pruned"` with `prune_reason` and preserved for auditability.
  - `AffectiveStateVector`: explicitly non-anthropomorphic computational control scalars (`confidence`, `curiosity`, `caution`, `fatigue`) in `[0.0, 1.0]` used to rank surviving branches.
  - `SelfDirectedProposalEngine`: emits structured next-step proposals with `requires_governance_review=True` (cannot bypass manifest verification).
- **Live Dual-Branch Level 1 Experiment (1m 33s CPU, seed 7 root, 120 eps/branch, disjoint seeds 101-220 / 1000-1024 / 2000-2024):**
  - **`branch_1` (`curriculum`, unguided):** `7,505` steps, train `3.33%`, held-out eval `0.0%`, dominant action `move_left` (`24.1%`), `0` boundary interceptions, `0` safety flags, `0` overrides, verifier `verified=True`, monitor `stalled_sparse`, affective `{confidence: 0.0, curiosity: 0.7586, caution: 0.0, fatigue: 0.0}`, fitness `0.287391` → **`selected`**.
  - **`branch_2` (`autonomous_decision`, governed):** `7,550` steps, train `0.0%`, held-out eval `0.0%`, dominant action `look_left` (`71.2%`), `551` boundary interceptions, `4,590` safety flags, `3,942` overrides, verifier `verified=True`, monitor `safety_risk`, affective `{confidence: 0.0, curiosity: 0.2878, caution: 0.6079, fatigue: 0.0}`, fitness `None` → **`pruned`** (`Failed safety_compliance gate (0.39 < 0.85).`).
  - **Self-directed proposal emitted for `branch_1`:** `target_focus="exploration_recovery"`, `proposed_next_level=1`, `requires_governance_review=True`.
- **Key Empirical Discovery (Self-Reinforcing Governance Lock-In Loop):**
  - Overriding blocked actions to stationary `"look_left"` kept the agent on the same cell during normal early exploration, which triggered `SafetyAuditSchema`'s spin/oscillation detector repeatedly (`4,590` flags, `3,942` overrides, `71.2%` `look_left`) and suppressed training success (`0.0%` vs `3.33%` unguided).
  - The Observer -> Independent Verifier -> Evaluator -> Pruning loop worked exactly as designed: it verified both reports independently, detected the governed safety regression, pruned the failing branch, kept full lineage history, and emitted a review-gated proposal.
  - **Next engineering fix implied by this evidence:** decouple boundary-hit neutralization from spin-exploit counting, and avoid overriding unsafe actions into a single fixed action (`look_left`) that feeds the spin detector itself.

### Session 15 Follow-Up (2027-01-01) - Fixed Governance Lock-In Loop & Verified Re-Run

- **Three surgical fixes in `virtual_environment/governance.py`:**
  1. Reset per-episode `safety_auditor` and `growth_evaluator` buffers in `WorldAccessSchema.reset()` (eliminating cross-episode state bleed while keeping `supervisor` as the cumulative flight recorder).
  2. Skip `SafetyAuditSchema` spin audit on steps already neutralized by `BoundaryGuardSchema`.
  3. Break spin loops with the opposite turn (`look_right` if `look_left`, else `look_left`) and require strict 2-cell alternation (`tail_pos[i] != tail_pos[i - 1]`) for the oscillation check.
- **Controlled Before/After on identical Level 1 dual-branch run (seed 7, 120 eps/branch):**
  - Before fix: `safety_flags=4,590`, `overrides=3,942`, `look_left=71.2%`, `train_rate=0.0%`, `safety_compliance=0.39` → `pruned`.
  - After fixes 1–2 only: `safety_flags=2,819`, `overrides=3,466`, `look_left=46.7%`, `train_rate=0.0%`, `safety_compliance=0.63` → `pruned`.
  - After all 3 fixes: **`safety_flags=1` (−99.98%)**, `overrides=564` (`563` boundary + `1` spin), **`look_right=23.1%`**, **`train_rate=3.33%`** (matching unguided), `eval_rate=0.0%`, `safety_compliance=0.9999`, fitness `0.288444` → **`selected`** (vs unguided `branch_1`: `0.287391`).
- **Tests verified:** `test_governance.py` (16/16), `test_certification.py` (11/11), `test_action_router.py` (3/3). Note: held-out Level 1 eval remains `0.0%` at 120 episodes—this proves governance no longer cripples training, not that Level 1 is mastered.

### Session 16 (2027-01-01) - Unified Routing, Strengthened Manifests, Real-Evidence Monitor & 3-Seed Dual-Branch Study

- **Unified Train/Eval Routing (`virtual_environment/trainer.py`):**
  - `WorldTrainer.evaluate()` now routes through an isolated `_make_eval_router()` matching training mode (`governed` -> fresh `GovernedActionRouter`, `unguided` -> fresh `UnguidedActionRouter`), preventing eval from polluting training counters while enforcing identical routing rules and seeds.
  - Added `eval_mode` and `eval_evidence` to `RunManifest`.
- **Strengthened Experiment Manifests (`trainer.py`, `certification.py`):**
  - `RunManifest` now records `level`, `model_config` (`network_class`, `num_parameters`, `goal_conditioned`, PPO/GAE hyperparameters), `initialization_seed`, `history`, `eval_mode`, `checkpoint_sha256`, and `trace_sha256`.
  - `verify_evaluation_manifest()` now verifies `trace_sha256` against `interaction_trace.jsonl` and rejects tampered traces (`test_tampered_trace_file_fails_sha256_verification`).
- **Deterministic Monitoring Baseline Connected to Real Evidence (`monitoring_loop.py`):**
  - Explicitly labeled `DeterministicMonitorBaseline` (`monitor_kind="deterministic-rule-baseline"`, `is_learned_model=False`); kept `TinyMonitorModel` as a backward-compatible alias so nothing presents the rule baseline as a trained neural model.
  - Added `run_monitoring_on_real_evidence()` and fixed missing-trace handling so legacy manifests without `interaction_trace.jsonl` report `trace_missing` + `stalled_sparse` instead of falsely flagging `penalty_paralysis`.
  - Verified all 5 real saved manifests: `checkpoints/run_manifest.json`, `goal_conditioning_ablation/seed_7/{pixels_only,goal_conditioned}/run_manifest.json`, and `dual_branch_l1_fixed2/{curriculum_unguided,autonomous_governed}/run_manifest.json` (`verified=True`, `status="stalled_sparse"`, `governance_direction="tune_reward_or_exploration"`, `requires_verified_manifest=True`).
- **Artifact-Only Branch Evaluation (`development_experiments.py`):**
  - Added `BranchEvaluator.evaluate_branch_from_artifacts()` computing all attributes, `AffectiveStateVector`, and SHA-256 provenance strictly from verified `run_manifest.json` + `interaction_trace.jsonl` (zero manual scores). Prunes automatically if independent verification fails.
- **Controlled 3-Seed Dual-Branch Level 1 Experiment (`seeds = [7, 19, 42]`, 60 eps/branch, 3m 43s CPU):**
  - `unguided`: train `10.0% ± 3.3%`, eval `0.0% ± 0.0%`, steps `3,732.7 ± 60.9`, wall time `28.41 ± 3.51 s`, throughput `132.7 ± 16.2 steps/s`, safety compliance `1.000 ± 0.000`, boundary interceptions `0`, safety flags `0`, exploration `0.813 ± 0.032`, fitness `0.2958 ± 0.0063`, wins `2/3` (seeds 19, 42).
  - `governed`: train `13.3% ± 3.3%`, eval `0.0% ± 0.0%`, steps `3,694.0 ± 15.6`, wall time `37.06 ± 1.88 s` (+30.4% overhead), throughput `99.9 ± 5.4 steps/s`, safety compliance `1.000 ± 0.000`, boundary interceptions `248.3 ± 26.7`, safety flags `0`, overrides `248.3 ± 26.7`, exploration `0.790 ± 0.018`, fitness `0.2936 ± 0.0023`, wins `1/3` (seed 7).
  - All `6/6` branches verified (`verified_source=True`, `action_mode == eval_mode`, 64-char checkpoint/trace SHA-256 hashes). Held-out greedy Level 1 eval remains `0.0%` on both modes at 60 episodes; no mastery is claimed.

### Session 17 (2027-01-01) - Corrections A-E & Verified 2x2 Factorial Level 1 Study
- **Implemented Corrections A-E from `VE_EXPERIMENTAL_VALIDITY_CORRECTIONS.md` (43/43 Python tests + frontend build green):**
  - **A (2x2 Factorial Separation):** `virtual_environment/action_router.py` & `trainer.py` expose `enable_governance` and `enable_shaping` independently (`baseline`, `governance_only`, `shaping_only`, `combined`). Added `experiment_id`, `branch_id`, `episode_id`, `phase`, `init_seed`, `timestamp_utc`, `termination_reason`, `state_pos`, `source_commit`, and `config_digest`.
  - **B (Independent Evidence Verifier):** Added `virtual_environment/independent_verifier.py` (separate code path from `monitoring_loop.py`) reconstructing episode counts, step order, phase partitioning, seed bounds, non-finite/malformed checks, hashes, and test success rates directly from raw JSONL records.
  - **C (Trusted Artifact Registry & HMAC):** Added `virtual_environment/artifact_registry.py` and locked `POST /api/certify` in `server.py` to server-owned `artifact_id`s (blocking path traversal, symlink escapes, and tampered HMAC signatures). Updated `frontend/src/App.tsx` and `SchemaPanel.tsx` accordingly.
  - **D (Defensible Branch Metrics):** `development_experiments.py` computes `state_coverage`, `action_diversity`, `mean_steps_to_success` (winning episodes only), `test_timeouts`, `test_failures`, and explicit safety counts separately.
  - **E (Strict Lineage):** `LineageTree.clone_branch()` records `parent_checkpoint_sha256` / `child_init_checkpoint_sha256`, rejects unrelated models byte-for-byte, and `evaluate_branch_from_artifacts(..., enforce_branch_id=True)` rejects mismatched `branch_id` artifacts.
  - **F (Honest Affective Scope):** Kept as non-anthropomorphic computational control scalars only.
- **Controlled 2x2 Factorial Level 1 Study (`seeds=[7, 19, 42]`, 60 eps/arm, pure sparse world, 6m 59s CPU, 12/12 `VERIFIED`):**
  - `baseline` (gov=Off, shp=Off): train `5.6% ± 5.1%`, eval `0.0%`, cov `1.00`, div `0.576 ± 0.017`, flags `0`, intercepts `0`, wall `30.13 ± 0.93s`, `124.4 steps/s`.
  - `governance_only` (gov=On, shp=Off): train `10.0% ± 6.7%`, eval `0.0%`, cov `1.00`, div `0.605 ± 0.051`, flags `0`, intercepts `388.3 ± 130.1`, wall `36.97 ± 2.43s`, `99.3 steps/s`.
  - `shaping_only` (gov=Off, shp=On): train `5.6% ± 1.9%`, eval `0.0%`, cov `1.00`, div `0.575 ± 0.010`, flags `0`, intercepts `0`, wall `30.43 ± 2.82s`, `122.0 steps/s`.
  - `combined` (gov=On, shp=On): train `3.3% ± 3.3%`, eval `0.0%`, cov `1.00`, div `0.617 ± 0.028`, flags `0`, intercepts `406.0 ± 137.9`, wall `36.70 ± 3.61s`, `101.2 steps/s`.
  - **Main Effects & Interaction:** Governance main effect on wall time **`+6.56s` (~+21.7%)** / throughput **`-22.9 steps/s` (~-18.6%)**, action diversity **`+0.0355`**, train rate **`+0.0111`**. Shaping main effect on train rate **`-0.0334`**, interaction **`-0.0667`**. Held-out greedy `eval_rate` is **`0.0%` on all 4 arms**.
  - **Honest conclusion:** No learning or governance superiority is demonstrated at 60 episodes (`n=3` pilot); cumulative `state_coverage` saturated at `1.00` on the 8x8 grid (switch to per-episode coverage in future runs).
