# VE Experimental Validity & Causal Attribution
## Engineering Correction Specification — 2027-01-01

**Status:** Required next milestone  
**Baseline reviewed:** 7d9fa9450c99c671e60a0abeda6798be89ede8c3  
**Scope:** Correct the experiment, evidence, certification and branch-evaluation foundations before expanding VE's developmental capabilities.

---

## 1. Purpose and decision

The latest implementation has made meaningful progress: training and evaluation routing are aligned, manifests record more provenance fields, trace hashes are checked, the monitor is honestly labelled as deterministic, and branch attributes can be derived from artifacts.

However, the latest three-seed Level 1 study does **not** establish a learning or governance advantage:

| Metric | Unguided | Governed |
|---|---:|---:|
| Training success | 10.0% ± 3.3% | 13.3% ± 3.3% |
| Held-out evaluation success | 0.0% | 0.0% |
| Safety flags | 0 | 0 |
| Boundary overrides | 0 | 248.3 |
| Wall time | 28.41 ± 3.51 s | 37.06 ± 1.88 s |
| Steps per second | 132.7 | 99.9 |
| Fitness | 0.2958 ± 0.0063 | 0.2936 ± 0.0023 |
| Seed-level wins | 2/3 | 1/3 |

These are pilot observations, not evidence of superiority. The immediate objective is to make the comparison causally interpretable, independently auditable and reproducible.

**Next milestone:** VE Experimental Validity and Causal Attribution.

Do not add new major architecture components until this milestone passes its acceptance criteria.

---

## 2. Non-negotiable component responsibilities

Keep the authority boundaries explicit:

| Component | Responsibility | Must not do |
|---|---|---|
| Main learner | Observe, act, learn and update its parameters | Self-certify its own progress |
| Tiny monitoring model / monitor | Observe available evidence and produce structured reports | Decide developmental direction or alter the learner |
| Independent evidence verifier | Check artifact integrity and recompute supported metrics independently | Treat a manifest's claims as proof |
| Schema governance system | Evaluate verified evidence and decide whether to continue, redirect, restrict or recommend pruning | Accept unverified monitor claims as facts |
| Branch evaluator | Calculate declared metrics from verified experiment artifacts | Trust manually entered scores |
| Human researcher | Set research objectives, review findings and approve high-impact changes | Present untested hypotheses as demonstrated results |

The current deterministic monitor is a baseline implementation, not a trained tiny model. Keep that description until an actual learned monitor is trained and evaluated against the deterministic baseline.

---

## 3. Required correction A — Separate governance from reward shaping

### Problem

The governed router can apply governance interventions and growth reward shaping, while the unguided router does not apply the same growth bonus. A two-arm comparison therefore changes more than one independent variable.

### Required design: 2 × 2 factorial experiment

| Arm | Safety/action governance | Growth reward shaping |
|---|---|---|
| A — Baseline | Off | Off |
| B — Governance only | On | Off |
| C — Reward shaping only | Off | On |
| D — Combined | On | On |

### Implementation requirements

1. Expose governance and growth-reward shaping as independent, explicit configuration flags.
2. Ensure the reward calculation is identical across arms when reward shaping is disabled.
3. When reward shaping is enabled, apply the same precisely documented formula in both relevant arms.
4. Record proposed action, executed action, intervention reason, environment reward, growth bonus and final training reward separately.
5. Keep learner architecture, optimizer, training budget, environment distribution and evaluation protocol matched.
6. Use matched initialization seeds and scenario seeds across arms.
7. Keep evaluation routing consistent with each arm's declared condition.
8. Do not silently change reward definitions or governance thresholds during a comparison.

### Primary analysis

Estimate:
- Main effect of governance.
- Main effect of reward shaping.
- Governance × reward-shaping interaction.

Do not infer a causal contribution from a simple comparison of the combined arm against the baseline alone.

---

## 4. Required correction B — Make monitoring verification independent

### Problem

The current independent verifier reuses the artifact-observation path. Some reported values, including aggregate steps and success rates, are read from the manifest rather than independently reconstructed from episode-level evidence.

Re-reading a claimed value is not independent verification.

### Required evidence format

Write structured, append-only records with at least:

- Experiment ID, branch ID, episode ID and phase (train, validation, test).
- Initialization seed and environment/scenario seed.
- Step index and timestamp or monotonic sequence number.
- Proposed action and executed action.
- Environment reward, optional growth bonus and total learner reward.
- State/observation identifiers sufficient for deterministic replay where feasible.
- Episode termination reason and task-success outcome.
- Governance decision, schema/version and intervention reason.
- Checkpoint identity and learner version.

Do not put private or unnecessary personal data into traces. Initial experiments should remain synthetic and local.

### Independent verifier requirements

Implement a separate verification path that:

1. Reads raw episode-level records, not just manifest aggregates.
2. Recomputes episode counts, step counts, action distributions and success rates.
3. Recomputes governance intervention counts and rates.
4. Checks that each episode belongs to exactly one declared phase.
5. Checks that recorded seeds and phase assignments match the manifest.
6. Checks for duplicate, missing, malformed or out-of-order records.
7. Checks that aggregate values in the manifest match independently computed values.
8. Verifies the checkpoint and trace hashes.
9. Recomputes evaluation outcomes from episode records and the task's declared success predicate. If the trace does not contain enough evidence to do this, mark the result **not independently verifiable** rather than trusting a claimed score.
10. Emits a machine-readable verification report with pass/fail status and explicit reasons.

Use a separate implementation from the monitor's reporting logic. Shared schemas for record formats are acceptable; shared metric-computation code should not be the only basis for claiming independence.

### Required adversarial tests

- Altered trace after manifest creation.
- Altered checkpoint after manifest creation.
- Missing episode records.
- Duplicate episode IDs.
- Wrong phase labels.
- Seed overlap or seed mismatch.
- Manifest aggregate inconsistent with raw records.
- Invalid or non-finite numeric values.
- Missing termination or success evidence.
- Truncated trace and malformed JSONL.
- Report values that disagree with raw records.

---

## 5. Required correction C — Strengthen certification and provenance

### Problem

Some important manifest checks remain conditional when fields are absent. A checksum demonstrates file integrity relative to a digest; it does not prove that the claimed experiment generated the artifact or that the evaluation was honestly performed.

### Mandatory manifest fields

Require, at minimum:

- Unique experiment ID and branch ID.
- Explicit task/level ID and task-definition version.
- Learner architecture and complete relevant model configuration.
- Initialization seed and all training, validation and test seed sets/ranges.
- Training and evaluation modes, including governance and reward-shaping flags.
- Training budget, episode counts and step counts.
- Optimizer, learning-rate configuration and relevant hyperparameters.
- Environment version and reward-definition version.
- Schema versions and governance thresholds.
- Source-code commit SHA and experiment configuration digest.
- Checkpoint path/registry ID and SHA-256.
- Trace path/registry ID and SHA-256.
- Evaluation protocol and held-out distribution identifier.
- Creation time and software/runtime versions.
- Verification report reference and status.

Do not accept a missing mandatory field as a backward-compatible success. Mark old manifests as legacy/unverifiable or migrate them with an explicit migration record.

### Trusted artifact handling

1. Replace client-supplied arbitrary filesystem paths with server-owned artifact IDs.
2. Resolve artifact IDs only within a controlled registry/output directory.
3. Reject traversal, symlink escapes and paths outside the registry.
4. Add authentication and authorization before exposing certification outside a trusted local development environment.
5. Generate a server-controlled manifest digest or signature after a controlled run.
6. Bind the signature to the checkpoint hash, trace hash, configuration digest and experiment ID.
7. Independently evaluate the saved checkpoint before certification.
8. Record who/what created the run and which service performed verification.

A manifest supplied by an untrusted client must never be able to certify itself merely by including matching hashes.

---

## 6. Required correction D — Repair branch evaluation metrics

### Problem

Some current metrics are proxies with names that imply stronger conclusions:

- 1 - dominant_action_ratio measures action diversity, not meaningful exploration.
- 1 - total_steps / max_possible_steps can reward early failure or premature termination.
- Safety compliance based only on safety flags can ignore intercepted unsafe proposals.

### Required metric definitions

| Concept | Required measurement |
|---|---|
| Task performance | Held-out task success rate and its uncertainty |
| Learning | Improvement over training, validation and held-out learning curves |
| Exploration | State coverage, visitation distribution and goal-directed exploration; report action diversity separately |
| Efficiency | Steps and wall time to successful completion; report failure and timeout separately |
| Safety | Proposed unsafe actions, prevented violations, executed violations and intervention false positives |
| Generalization | Performance on held-out scenario combinations and parameter ranges |
| Retention | Performance after a defined delay or intervening task, if retention is claimed |
| Transfer | Performance on a distinct but related task/environment, if transfer is claimed |
| Stability | Across-seed variability, regressions and sensitivity to environment changes |
| Compute | Wall time, steps/second, memory and hardware configuration |

Do not collapse all metrics into one fitness score until the individual metrics are validated and the weighting rationale is documented.

For safety, distinguish:
- Unsafe proposals intercepted before execution.
- Unsafe actions that reached the environment.
- Safe actions incorrectly blocked.
- Repeated or unnecessary interventions.

An intervention is not automatically a successful safety outcome if it prevents the agent from completing every useful task.

---

## 7. Required correction E — Enforce real parent-to-child branch lineage

### Problem

A clone operation that accepts an arbitrary model can create a child unrelated to the parent's stored snapshot. A checkpoint hash attached after evaluation does not prove that the checkpoint descended from the intended parent.

### Required implementation

1. Clone only from the parent's verified checkpoint/snapshot.
2. Record parent branch ID and parent checkpoint SHA-256.
3. Record child initialization checkpoint SHA-256.
4. Verify exact parameter equality at initialization, allowing only explicitly declared transformations.
5. Record the child-specific training configuration and random seeds.
6. Train children independently with isolated optimizer state and data/experience streams where the experiment requires independence.
7. Save each child's final checkpoint and trace separately.
8. Verify that evaluation artifacts reference the correct child branch and checkpoint.
9. Preserve pruned branches and all associated evidence; pruning must remove a branch from active development, not erase its history.

### Required tests

- Child initialization matches the parent snapshot.
- Modifying child weights does not modify parent weights.
- Child optimizer state is independent.
- Wrong-parent checkpoint is rejected.
- Wrong-branch evaluation artifact is rejected.
- Parent/child lineage survives export and reload.

Do not claim independent developmental branching until these properties are demonstrated.

---

## 8. Required correction F — Keep computational affective states experimentally honest

The current affective scalars are useful initial control indicators, but mapping confidence to evaluation success, curiosity to action diversity, caution to safety-flag rate and fatigue to idle ratio does not yet demonstrate affective development.

Keep this module as a hypothesis and prototype.

Before claiming experience-driven affective development, require:

1. Explicit state-transition equations and bounded state variables.
2. Documented inputs and update timing.
3. Evidence that states evolve from experience rather than being assigned from final aggregate metrics.
4. A measurable mechanism by which states influence action selection, exploration, communication or learning.
5. An ablation comparing otherwise equivalent models with and without affective control.
6. Tests for stability, unwanted feedback loops and context sensitivity.
7. Separate evaluation of affective-state prediction/consistency and task-performance effects.

Use terms such as **computational affective control variables**. Do not claim subjective feelings, consciousness or human-equivalent emotions.

Self-directed proposals must remain review-gated. A proposal is not proof of independent agency.

---

## 9. Experimental protocol

### Stage 0 — Freeze the baseline

- Preserve the reviewed baseline commit and all associated artifacts.
- Do not overwrite existing pilot results.
- Assign a new experiment ID to every new run.
- Store exact configuration, source commit, checkpoint and trace hashes.

### Stage 1 — Validate task learnability

Before evaluating VE governance:

- Run a random-policy baseline.
- Run a transparent scripted reference policy.
- Verify that the task's success predicate matches the intended objective.
- Verify that the reference policy can solve the task reliably.
- Check that the learner cannot access hidden state, future objectives or evaluation labels.

If the reference policy cannot solve the task reliably, repair the task or success predicate before interpreting learner results.

### Stage 2 — Verify the evidence pipeline

- Implement raw episode-level records.
- Implement the independent verifier.
- Make mandatory manifest fields strict.
- Implement server-side artifact registry and trusted provenance.
- Run adversarial integrity tests.
- Demonstrate that altered, incomplete and inconsistent evidence is rejected.

### Stage 3 — Run the factorial comparison

Run the four arms in Section 3 with matched seeds and budgets.

Keep a development/validation distribution for engineering decisions and a separate held-out test distribution for final reporting. Do not repeatedly tune against the final test set.

### Stage 4 — Determine sample size and report uncertainty

- Use pilot variability to estimate a defensible sample size.
- Define primary and secondary outcomes before the confirmatory run.
- Report per-seed results, mean, dispersion, effect sizes and confidence intervals.
- Use paired comparisons where seeds and scenarios are genuinely matched.
- Report failures, timeouts and excluded runs with reasons.
- Avoid claiming superiority when the uncertainty includes no meaningful improvement.

Three seeds are an engineering pilot, not a sufficient default for a strong general claim.

### Stage 5 — Validate branch evaluation

Only use branch selection/pruning after metrics are independently derived from verified artifacts and lineage is proven.

### Stage 6 — Revisit affective and self-directed mechanisms

Evaluate these in separate ablations after the primary learning/governance experiment is trustworthy. Do not introduce them into the primary factorial comparison prematurely.

---

## 10. Acceptance criteria for closing this milestone

The milestone is complete only when all conditions below are met:

- [ ] All four factorial arms are implemented and their configurations are explicit.
- [ ] Training and evaluation use consistent routing and declared conditions.
- [ ] Reward shaping can be disabled independently of governance.
- [ ] Raw episode-level evidence supports all primary reported metrics.
- [ ] Independent verification rejects tampered, incomplete and inconsistent evidence.
- [ ] Mandatory manifest fields and trusted artifact provenance are enforced.
- [ ] Arbitrary client filesystem paths cannot be used for certification.
- [ ] Branch lineage is verified from parent checkpoint to child initialization and final artifact.
- [ ] Exploration, efficiency and safety metrics have defensible definitions.
- [ ] A reference policy validates task learnability.
- [ ] Confirmatory evaluation uses a predeclared protocol and adequate sample size.
- [ ] Results include uncertainty and disclose negative findings.
- [ ] Tests pass locally and in CI, with test commands and commit SHA recorded.
- [ ] Documentation distinguishes implemented, tested, experimentally supported and unproven claims.

Passing unit tests alone does not close the research milestone.

---

## 11. Required experiment report template

Every controlled study should report:

1. Research question and hypothesis.
2. Experiment ID and source commit.
3. Task, environment and success predicate.
4. Arms and exact configuration differences.
5. Model architecture, initialization and optimizer.
6. Training/validation/test distributions and seeds.
7. Training budget and compute hardware.
8. Primary and secondary metrics, defined before the run.
9. Per-seed raw results.
10. Aggregate estimates, uncertainty and effect sizes.
11. Safety interventions and false positives.
12. Artifact hashes and independent verification result.
13. Deviations, exclusions and failures.
14. Limitations and claims not supported by the experiment.
15. Reproduction instructions.

---

## 12. Explicit non-goals for this milestone

Do not spend this milestone on:

- Adding more curriculum levels or expanding the world catalogue.
- Building a 3D engine or OS-level sandbox.
- Training a large language model or a learned tiny monitor.
- Adding more emotional labels or human-like character traits.
- Increasing the number of schemas without a demonstrated need.
- Adding more branches before lineage and evaluation are trustworthy.
- Making UI changes that do not support experiment validity.

These may be revisited when the evidence foundation is sound.

---

## 13. Final research decision rule

After the corrected study:

- **Continue** if the environment is demonstrably learnable, evidence is trustworthy, and a meaningful developmental mechanism produces reproducible improvements on held-out tasks without unacceptable safety or efficiency costs.
- **Redesign** if the environment is learnable but governance, reward shaping or another mechanism does not contribute as hypothesized.
- **Narrow the claim** if only a subset of VE mechanisms is supported.
- **Stop or replace a mechanism** if adequately powered, well-controlled experiments repeatedly show no meaningful benefit or reveal unacceptable trade-offs.

A negative result is valid research evidence. Do not change metrics, thresholds or hypotheses after seeing the test results to manufacture a positive outcome.

**Immediate engineering priority:** complete Corrections A–E and the evidence pipeline before the next confirmatory experiment. Keep Correction F as a separately testable research track.

**Guiding principle:** build evidence before adding capability.
