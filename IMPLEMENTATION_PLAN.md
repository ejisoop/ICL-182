# Implementation Plan

Project: *Can One Attention Layer Help a Recurrent Model Learn Rules from Examples?*
Source of truth: `RESEARCH_PROPOSAL.md`. This plan was written before any main-experiment results existed. The analysis plan in §6 is pre-registered and must not change after results are seen. Any later deviation is recorded in `EXPERIMENT_LOG.md` and the final report.

## 1. Environment (inspected 2026-11-18)

| Item | Value |
|---|---|
| Hardware | 7× NVIDIA L40S (46 GB) on a shared lab server; 128 CPU cores; 377 GB RAM |
| GPU policy | user `eric` may run **at most 2 GPU processes in total** (all sessions/projects). This is enforced by `scripts/run_experiments.py`, which counts every process eric has on the GPUs. |
| Python | 3.11 (uv venv at `.venv`) |
| PyTorch | 2.7.1+cu126, Triton 3.3.1 |
| Flash Linear Attention | `flash-linear-attention==0.6.0`. `fla.layers.GatedDeltaNet` works on L40S (forward and backward smoke test passed). |
| Existing repository | Only `CLAUDE_CODE_PROMPT.md` and `RESEARCH_PROPOSAL.md`. There was no prior code. |

## 2. Task design (`src/data/`)

* **Language.** Every token is a word. Assignments are `v = n`. Built-in updates are `set|add|sub|mul v arg`, where `arg` is a number or a variable. Made-up commands are `cmd v arg`, with `cmd ∈ {dax, wug, blick, fep, zup, kiki, toma, lorp}`. Variables are `a`–`h`. All arithmetic is **mod 13**, so every value and answer is a single token in `0..12`.
* **Demonstration.** Format: `D v = x ; cmd v n ; v -> result .`. Each demonstration is *individually unambiguous*: the result under the true operation differs from the result under each of the other three operations.
* **Prompt.**
  * Demonstrations: `<bos>`, then the interleaved demonstrations for 3 made-up commands (1 target and 2 distractors, k demonstrations each), then `Q <query program> <var> ->`.
  * Direct-definition control: `<bos> M cmd means op .` for the same 3 commands, then the same query.
* **Query program (fixed complexity).** *Final (after calibration, see §5 and EXPERIMENT_LOG):* **two initialisations followed by 3 updates** (`n_init=2`, `n_stmts=3`). Exactly one update uses the target command; the others are built-ins. *(The original plan used 3 inits + 4 updates. That proved to be at the floor in pilot v1 and was changed before any main run.)*
* **Paired case.**
  * The two prompts share the query program, initial values, query variable, distractor commands, their meanings and their demonstrations.
  * The target meanings differ (A ≠ B). Only the target command's demonstrations differ between the two prompts.
  * The query variable is chosen so that its final value differs between A and B.
  * Demonstrations are nested across k: the prompt for k uses a subset of the demonstrations for k_max = 8.
  * Consequently, at k = 0 the two prompts are *identical text with different answers*, so paired accuracy is exactly 0 by construction. This serves as a sanity floor.
* **Interpreter** (`interpreter.py`). It parses rendered text and is independent of the generator. All ground-truth answers come from it.
* **Splits / leakage.**
  * A query-program *template* is (target position, built-in ops, data flow = which variable slot each statement updates and reads/argument type). For the final 2×3 task there are 10,368 templates, split 8,376 / 1,010 / 982 (train / val / test).
  * Templates are hashed deterministically into train (80%), val (10%) and test (10%).
  * Training, validation and test therefore use disjoint program structures. Exact-program leakage is tested as well.
* **Training data.**
  * Generated on the fly. Example *i* of seed *s* is a deterministic function of (*s*, *i*), so the stream is identical across architectures for the same seed and resumption is exact.
  * Mix: 75% demonstration prompts with k ~ U{0..8} and 25% direct-definition prompts.
  * Every training prompt is one side of a freshly generated case from the train templates, so training and test distributions differ only in template structure.
  * Loss is applied at every interpreter-determined result position: the token after each `->` (demonstration results and the final answer).
* **Fixed evaluation data.**
  * `data/test_cases.jsonl`: 1000 paired cases from the test templates.
  * `data/val.jsonl`: 3000 prompts from the val templates.
  * Both are generated with fixed seeds by `scripts/generate_data.py`, and SHA-256 hashes are recorded in `data/data_manifest.json`.

## 3. Models (`src/models/`)

All models are pre-norm residual stacks of 8 blocks with d_model = 256. Each block applies a mixer and then a SwiGLU MLP (hidden size 704). The remaining components are the same in every model:
* RMSNorm.
* Untied embedding and LM head, with the same vocabulary of 44 tokens.

| Model | Mixers | Params |
|---|---|---|
| `pure` | 8 × `fla.layers.GatedDeltaNet` (4 heads × 64, expand_v = 1, short conv 4, output gate) | 7,015,232 |
| `hybrid_early` | GDN, except layer **2** = causal softmax MHA (4 heads × 64, RoPE) | 6,944,504 |
| `hybrid_middle` | attention at layer **4** | 6,944,504 |
| `hybrid_late` | attention at layer **6** | 6,944,504 |

* **Convention.** The hybrid replaces the *mixer* of one block with attention and keeps depth, MLP and norms unchanged.
* **Parameter gap.** The hybrids have 1.0% fewer parameters than the pure model, because one GDN mixer (333k params) is larger than one attention mixer (262k). The gap goes against the hypothesis, so it cannot explain a hybrid advantage. It is reported, not compensated.

## 4. Training (`src/training/`, `configs/base.yaml`)

* **Optimiser.** AdamW with lr 1e-3, betas (0.9, 0.95), weight decay 0.1 on matrices, and gradient clipping at 1.0.
* **Schedule and precision.** 1000 warmup steps, then cosine decay to 10%. Batch size 128. bf16 autocast.
* **Steps.** Identical for all architectures. The value is fixed after the pilot (§5).
* **Logging.** Train loss, answer loss, learning rate, gradient norm and elapsed time are logged every 50 steps. Validation answer loss and accuracy (overall, ICL and definition) are logged every 1000 steps.
* **Checkpoints and metadata.**
  * Checkpoints are saved every 2000 steps, including optimiser and RNG state. Training resumes automatically.
  * `metadata.json` stores the configuration, parameter breakdown, environment, hardware and duration.
* **Seeds.** 0–4 for every architecture, giving 4 × 5 = 20 runs. Seed *s* fixes both the initialisation and the training-data stream, so all architectures with seed *s* see identical data.
* **Checkpoint used for test.** The **final** checkpoint is evaluated. There is no early stopping and no checkpoint selection on test data.

## 5. Pilot (calibration only)

* **Runs.** `pure` and `hybrid_middle` with **seed 100**, which is not a main-experiment seed, for 10k steps.
* **Purpose.** Validate the pipeline end to end, measure throughput, and choose the step budget.
* **Budget criterion, decided before the pilot.** Choose the step budget so that 20 runs fit in the available GPU time and validation ICL accuracy of the pilot models has clearly left chance. The test set is not used for calibration. The budget is fixed for all architectures before any main run.

* **What actually happened (deviation, documented in EXPERIMENT_LOG).**
  * Pilot v1 (3×4 task) sat near the floor (≈21% validation accuracy for both architectures) and was stopped.
  * Two calibration rounds followed, both with **pure only** and validation data only, under rules stated before each round.
  * Round 2 (20k steps; {2×2, 2×3} × lr {1e-3, 2e-3}) selected **2×3, lr 1e-3, 20k steps**.
  * The ≥70% definition-accuracy target was not reached by any configuration (best 55%), so the fallback clause applied.

## 6. Pre-registered evaluation and analysis

**Evaluation.**
* All 20 models are evaluated on the identical 1000 test cases.
* ICL is evaluated with k ∈ {0, 1, 2, 3, 4, 6, 8} demonstrations per command. The control (definition) condition is also evaluated.
* Each case contributes 2 prompts per condition, for 16,000 prompts per model.
* The prediction is the argmax over the full vocabulary. A non-number counts as wrong.

**Metrics.**
* Paired accuracy: the fraction of pairs where both prompts are correct.
* Individual accuracy.
* Accuracy by operation, by target command, by k and by seed.
* Validity rate of the output format.

**Statistical unit.** The **training seed** (n = 5 per architecture) is the unit for all between-architecture inference. Test prompts are never treated as independent replicates of training runs. Example-level uncertainty is addressed separately by a hierarchical bootstrap that resamples seeds within each architecture and test cases shared across architectures.

**Primary endpoint (H1).** *ICL paired accuracy averaged over k ∈ {1, 2, 3, 4, 6, 8}*, compared for each hybrid against pure.
* Welch t-test on the 5 vs 5 per-seed values, with Holm correction across the 3 hybrid-vs-pure comparisons.
* Exact permutation test (252 relabelings) as a robustness check.
* Report the mean difference, 95% CI, Cohen's d and the hierarchical-bootstrap CI.
* Secondary: the same comparison at each k, and a small-demonstration endpoint (mean over k ∈ {1, 2}). These are reported descriptively with uncorrected p-values flagged as exploratory.

**H2 (placement).**
* One-way ANOVA and Kruskal–Wallis across early, middle and late on per-seed primary-endpoint values.
* Pairwise Welch tests with Holm correction.

**H3 (rule inference vs execution).**
* For each seed, compute d = (ICL primary endpoint) − (definition paired accuracy).
* The interaction (hybrid advantage in ICL minus hybrid advantage in control) equals mean_hybrid(d) − mean_pure(d).
* Test it with Welch and permutation tests for each placement, with Holm correction.
* Ceiling effects in the control will be checked and reported, because they can make the interaction uninterpretable.

**Significance.** α = 0.05 (two-sided). With n = 5 seeds, power is limited. Non-significant results will be reported as inconclusive, not as evidence of no effect.

## 7. Deliverables

* Code: `src/`, `scripts/` and `tests/` (pytest).
* Outputs: checkpoints in `checkpoints/main/`, raw per-prompt predictions in `results/raw/`, tables in `results/tables/`, figures (PNG and PDF) in `results/figures/`, and the report in `reports/FINAL_REPORT.md`.
* Documentation: `README.md` and `EXPERIMENT_LOG.md`.

## 8. Risks and mitigations

* **Ceiling or floor effects** would make all architectures look identical. The pilot checks for this. If both architectures saturate, this is reported honestly. Changing difficulty would be a documented protocol deviation made *before* the main runs.
* **GPU contention from other users or sessions.** The scheduler waits for the global cap, and jobs resume from checkpoints.
* **The `fla` Triton kernels are non-deterministic in their reductions**, so bit-exact reproducibility of training is not guaranteed. Evaluation given a checkpoint is deterministic.

## 9. Experiment 2: ambiguous demonstrations (pre-registered 2026-11-19, before any Experiment-2 run)

**Motivation (from Experiment 1).** In Experiment 1 one individually unambiguous demonstration already identified the meaning: ICL accuracy at k = 1 equalled the definition control in every model. The hypotheses about *rule inference* were therefore not really exercised. Experiment 2 makes inference necessary and keeps everything else fixed.

**Task change (only change).** `data.ambiguous_demos: true` (`configs/ambiguous.yaml`).
- Every demonstration (target and distractors) is consistent with **exactly two** operations: the true one and a "confuser" drawn uniformly from the other three. The (init, arg) pair is then drawn uniformly from those realising exactly that pair.
- One demonstration never identifies the meaning. k demonstrations identify it unless all share the same confuser, which happens with probability 3^(1−k): 0% identifiable at k = 1, ≈ 67% at k = 2, ≈ 96% at k = 4.
- Query programs (2 inits + 3 updates), templates and splits, model sizes, optimiser, 20k steps and seeds 0–4 are all unchanged.
- Fixed data: `data/amb/` (hashes in `data/amb/data_manifest.json`). There is no calibration: execution difficulty is unchanged from Experiment 1.

**Design.** 4 architectures × seeds 0–4 = 20 runs (`checkpoints/amb/`, `results/raw_amb/`). The final checkpoint is evaluated on 1000 paired cases × {k = 0,1,2,3,4,6,8, definition}.

**Analysis (`scripts/analyze_exp2.py`).** Endpoints are as in §6: ICL paired accuracy over k ∈ {1,2,3,4,6,8} (primary), k ∈ {1,2} (small-k), definition paired accuracy, and the ICL − definition interaction.

The **primary test is now the seed-paired one.** Experiment 1 showed that architectures sharing a seed share the outcome regime, so the seed is a blocking factor. This decision is made before any Experiment-2 data exist.
- **H1:** for each hybrid vs pure, a paired t-test on the 5 per-seed differences of the primary endpoint, Holm-corrected over the 3 hybrids. Also reported: an exact sign-flip permutation test (32 sign patterns), the mean difference with 95% CI, and, secondarily, the Experiment-1 unpaired tests (Welch, permutation, hierarchical bootstrap).
- **H1 small-k:** the same tests on k ∈ {1,2}, Holm-corrected separately.
- **H2:** repeated-measures comparison of the three placements. Friedman test, plus paired t-tests between placements with Holm correction.
- **H3:** the per-seed interaction (hybrid − pure on ICL) − (hybrid − pure on definition), tested with a paired t-test and sign-flip permutation, Holm over 3.
- **Exploratory:**
  - accuracy split by whether the shown demonstrations identify the meaning (via the interpreter's consistent-op set);
  - accuracy on non-identifiable prompts relative to the 50% Bayes ceiling for picking between 2 ops;
  - per-k differences.

**Expected pattern if H1 is true:** hybrid > pure in ICL at small and intermediate k, with a smaller or no difference in the definition control.

*Addendum, written before any Experiment-2 run.* With n = 5 seeds the exact sign-flip test has a minimum attainable two-sided p of 2/32 = 0.0625. It is therefore reported as supporting evidence only, and **the decision rule is the Holm-corrected paired t-test at α = 0.05**. `scripts/analyze_exp2.py` was dry-run on synthetic predictions in the scratchpad (not `results/`) to check that it recovers injected effects.

## 10. Post-hoc follow-ups (not pre-registered; pointers)

These were designed after seeing Experiment-1 results. Each design and its reading rule or prediction was written in `EXPERIMENT_LOG.md` *before* the runs. Results are reported as exploratory (report §10, §10.1).
- **Data vs init** (`configs/seedsplit_jobs.json`): pure model, data-stream seed × init seed. EXPERIMENT_LOG "Exploratory follow-up".
- **Experiment A, early-layer init transplant** (`configs/earlyinit_jobs.json`, `--early-init-seed`). EXPERIMENT_LOG Phase 7. The prediction failed.
- **Experiment 2 post-hoc additions:** the per-run take-off / k = 1 ceiling table and within-seed concordance (`exp2_runs.md`) were added after seeing Experiment-2 results and are labelled exploratory in the report (§11.2–11.3).

## 11. Load-scaling pilot (pre-registered 2026-11-21 00:05, before any pilot run)

**Question.** Is the direction viable at this scale at all? Does one attention layer help once the number of command bindings a prompt holds exceeds what a Gated DeltaNet state can store, with program execution made trivial so the take-off lottery of Experiments 1–2 cannot decide the outcome?

**Task** (`src/data/recall.py`, `configs/recall.yaml`).
- N distinct made-up commands from a pool of 512. Each means "add c" (mod 13), with c drawn fresh per prompt.
- Bindings use one format per prompt:
  - "icl": `D cmd x = y ;` (inference: c = y − x);
  - "definition": `M cmd c ;` (control).
- Then 8 queries `Q cmd x -> a ;` on distinct bound commands. Only query answers are supervised. Chance is 7.7%.
- Training: N uniform over {4, 8, 16, 32, 64, 128}, 25% definition prompts.
- A GDN head's key space is 64-dimensional, so N = 64–128 should exceed what one head can store without interference.

**Design.**
- Same models and optimiser as Experiments 1–2.
- Batch 64, 20k steps; the measured speed is ~0.5 s/step (smoke test, seed 99, not analysed).
- 4 architectures × seeds {0, 1} = 8 runs (`checkpoints/recall/`).
- Fixed test set: 250 prompts × 8 queries for every (N, format). That is 2000 queries per cell (`data/recall/test.jsonl`, sha256 `fe75dce5…`).

**Primary readout.** Query accuracy in the icl format at N = 128 (and N = 64), hybrid − pure, per seed (`scripts/analyze_recall.py`). With 2 seeds this is a descriptive pilot: no significance test, and the rules below are fixed now.

**Decision rules**, applied in order:
1. **Failed run:** a run whose icl accuracy at N = 4 is < 50% did not learn the task. It is reported as such, and differences involving it are not interpreted as capacity effects. If pure fails in both seeds and some hybrid learns in both, that is reported as a *learnability* separation.
2. **Load too low:** in both seeds, pure's icl accuracy at N = 128 is ≥ 90% of its N = 8 accuracy. The state is not stressed. Next step: extend N (≥ 256) before any conclusion.
3. **Separation (direction alive):** some hybrid beats pure by ≥ 10 pp at N = 128 (icl) in **both** seeds. Next step: a pre-registered confirmatory experiment with ≥ 5 seeds, Holm-corrected seed-paired tests and placement comparison.
4. **Inconclusive:** a hybrid beats pure by ≥ 10 pp at N = 128 in exactly one seed. Next step: add seeds before concluding.
5. **"Cooked" at this scale:** pure degrades with load (rule 2 not met), and no hybrid beats it by ≥ 10 pp at N = 128 in either seed. Conclusion: one attention layer does not rescue binding capacity here, and the direction is not worth pursuing at this model size.

**Secondary (descriptive):**
- the same tables for the definition format;
- the icl − definition gap per N (an H3 analogue);
- accuracy by position of the queried binding at N = 128 (recency).

## 12. MQAR load-scaling pilot (pre-registered 2026-11-23 PST, before sizing or training)

**Question.** Does replacing one Gated DeltaNet mixer with causal softmax attention improve associative recall under binding load?
The failed §11 pilot combined retrieval with modular arithmetic, which left both observed runs near chance even with explicit definitions.
MQAR makes the supervised answer the stored value itself and uses an all-attention transformer as a positive control.

### 12.1 Task, models and measurements

- Use the 512 existing command tokens as keys and 64 new value tokens `v0` through `v63`.
  Start each prompt with `<bos>` and emit `N` bindings `M k v ;` with distinct keys in random order and independent uniform values.
  Then sample eight distinct bound keys in random order and emit `Q k -> v ;` for each, using four distinct queries at `N = 4`.
  Supervise only the query answer tokens, with causal next-token cross-entropy over the full vocabulary.
  At evaluation, take the argmax over the 64 legal values, for a chance accuracy of 1/64 (1.5625%).
- Train with `N` uniform over `{4, 8, 16, 32, 64, 128, 256}` and a deterministic stream keyed by training-data seed and example index.
  Architectures with the same seed share data and use that seed for initialization.
  Freeze 100 validation prompts and 250 test prompts per `N`, from separate deterministic streams with split hashes in `data/mqar/data_manifest.json`.
  This yields 400 validation and 1,000 test queries at `N = 4`, and 800 validation and 2,000 test queries at each other load.
  Record zero-based binding rank from oldest to newest for every query.
- Use the same eight pre-norm residual blocks, `d_model = 256`, four mixer heads, SwiGLU, untied embeddings, and optimizer as in `configs/base.yaml`, with the MQAR vocabulary in all arms.
  In `transformer` every mixer uses the hybrids' existing causal SDPA and RoPE.
  The three hybrids replace one mixer at zero-based layer 2, 4 or 6.
  For `gdn_head_dim = 32`, reduce only the GDN query and key head width from 64 to 32, holding GDN value head width and attention head width at 64.
  Record parameter counts without scaling any other model component to compensate.

### 12.2 Sizing and validation-only learnability gates

1. First size one otherwise representative `hybrid_middle` run (`gdn_head_dim = 64`, seed 99, 400 steps, batch 64) using GNU `/usr/bin/time -v`.
   Record peak RSS, peak observed threads, CPU utilization, seconds per step and GPU memory headroom.
   Use `num_workers = 0`, one thread for OMP, MKL, OpenBLAS and Inductor, the scheduler with `--max-jobs 2`, mandatory headroom checks and `systemd-run --user --scope` hard memory and task caps.
   Use the initial 4 GiB and 128-task caps from Phase 8, with any sizing-driven operational adjustment logged before fan-out.
   Run on the authorized Thunder Compute L40, with one GPU available and a hard ceiling of two distinct GPUs across concurrent jobs.
   On the dedicated six-vCPU Thunder host, require at least 8 GiB available RAM, a one-minute load average below 4.5 and fewer than 2,048 tasks in the user slice.
2. Run `transformer`, seed 0, for at most 5,000 steps, with batch 64 and validation only.
   Abort at step 2,000 if the logged train answer loss over steps 1,951–2,000 is within 0.05 of `ln(64) = 4.158883`.
   Diagnose task generation, masking and the learning rate from the existing train and validation evidence if the abort fires.
   The gate passes if the step-5,000 validation query accuracy is at least 90% at `N = 16`.
   If the transformer gate fails, stop and report the failure before running anything else.
3. After the transformer passes, run `pure`, `gdn_head_dim = 64`, seed 0, for 5,000 steps with the same batch and optimizer schedule, using validation only.
   This run must reach at least 90% validation query accuracy at `N = 8` at step 5,000.
   If it fails, report it before launching the pilot.

### 12.3 Pilot arms and analysis

Launch the pilot only after both gates pass, with fresh initialization and a full 20,000-step schedule, batch 64 and the remaining `configs/base.yaml` optimizer settings.
Run two jobs at a time within resource headroom, with seeds `{0, 1}` in every arm, for 14 runs total.

| Arm | GDN key head width | Architectures | Runs |
|---|---:|---|---:|
| A | 64 | `transformer`, `pure`, `hybrid_early`, `hybrid_middle`, `hybrid_late` | 10 |
| B | 32 | `pure`, `hybrid_middle` | 4 |

Evaluate each run on the fixed test set only after it reaches the final checkpoint.
Keep one raw CSV row per query and report query accuracy per `N`, hybrid minus pure accuracy in percentage points by seed and matching head width, and accuracy by binding rank at `N = 128` and `N = 256`.
Show seeds individually in all comparisons and use 16 equal-width binding-rank bins for the recency figures, with exact rank scores also tabulated.
Placement ordering, the load curves, the recency profiles and the shift in pure-GDN degradation under Arm B are descriptive only.
Report the degradation point as the first tested `N > 8` below 90% of the same seed's `N = 8` accuracy, or record that this point was not reached.

### 12.4 Ordered decision rules

1. **R1, failed run.** Test query accuracy below 90% at `N = 8` is a learnability failure.
   Report each failure and exclude capacity interpretations involving that run.
2. **R2, broken control.** Transformer test accuracy below 90% at `N = 128` in either seed indicates a task or budget issue.
   Report it before interpreting capacity differences.
   Passing this threshold in both seeds is the positive-control requirement used by R6.
3. **R3, load too low.** If 64-dim pure at `N = 256` retains at least 90% of its `N = 8` accuracy in both seeds, use Arm B as the primary readout.
   Continue to R4 and R5 in Arm B and report R3 alone if neither qualifying gap occurs.
4. **R4, separation.** A hybrid beats pure by at least 10 percentage points at the same `N` (128 or 256) and matched GDN head width in both seeds.
   If R3 routed the decision to Arm B, use only Arm B for this decision.
   Propose a confirmatory experiment with at least five seed-paired runs per architecture, a Holm correction and a placement comparison, without launching it.
5. **R5, inconclusive.** If R4 is unmet, a matched comparison reaches the 10-point threshold at exactly one of the two seeds.
   If R3 routed the decision to Arm B, use only Arm B for this decision.
   Propose more seeds.
6. **R6, no rescue.** If pure degrades with load (R3 is unmet), the transformer passes R2, and no eligible hybrid reaches the 10-point threshold in either seed, conclude that one attention layer does not rescue capacity at this scale.

Use unrounded accuracies at decision thresholds and require eligible runs in both seeds to classify a matched comparison as R4 or R5.
If failures or missing evidence make the next decision rule ambiguous, report what can be established and ask before interpreting further.
This is a two-seed descriptive pilot and has no significance tests.
Stop after reporting, with any future ICL inference variant requiring separate approval.

## 13. Compact MQAR validation study (pre-registered 2026-11-23 PST)

The user stopped the original §12 gate after sizing showed that the full pilot would take roughly 15–20 hours on one L40.
This study replaces that execution plan with a smaller, validation-only comparison in a 30-minute window ending at 19:23 PST.
The §12 pilot and its test-set rules remain unexecuted.

### 13.1 Design

- Use the same MQAR generator, fixed validation set, 64 legal answer values and all seven binding loads in §12.
  The test file remains off the training host.
- Use four layers, width 128 and four heads of width 32 for every mixer.
  Compare the transformer with four causal attention layers, pure GDN with four recurrent mixers, and the middle hybrid with one attention mixer at zero-based layer 2.
  Use seed 0 for both initialization and the data stream in each model.
- Start with a single `hybrid_middle` sizing run (seed 99, 400 steps) using GNU `/usr/bin/time -v`.
  Measure steady-state step time, CPU utilization, peak RSS, peak observed threads and GPU memory.
  Use the single Thunder L40, zero loader workers, one BLAS/OMP/Inductor thread, mandatory headroom checks, the 4 GiB and 128-task scope limits and the scheduler's `--max-jobs 2`.
  Run the three study jobs serially to evaluate the gates before proceeding.
- Train each study model for 1,500 steps at batch 64 with the base AdamW settings, a 300-step warmup and cosine decay to 10% of the base LR.
  Log every 50 steps and validate and checkpoint every 500.

### 13.2 Ordered gates and readout

1. Start the transformer after the sizing job completes within the resource caps.
   Stop it after step 1,000 if the mean training answer loss over steps 951–1,000 is within 0.05 of `ln(64)`.
   The transformer must reach at least 90% validation query accuracy at `N = 16` at step 1,500.
   If either gate fails, report the failure and stop the study.
2. If the transformer passes, run pure GDN.
   Pure must reach at least 90% validation query accuracy at `N = 8` at step 1,500.
   If it fails, report the failure and stop before the hybrid comparison.
3. If pure passes, run the middle hybrid and report final validation accuracy by load for all three models.
   If the hybrid is below 90% at `N = 8`, report a hybrid learnability failure and withhold capacity interpretations for it.
   Show the pure-versus-hybrid gap at `N = 128` and 256 and give the transformer accuracies alongside it.
   A load supports a preliminary capacity comparison only if the transformer reaches at least 90% at that load.
   Treat all differences as descriptive single-seed validation results.
4. Stop at the wall-clock limit if the sequence is incomplete and report the last completed measurements.
   No fixed test evaluation, extra seed, reduced-width arm, additional placement or inference variant is part of this study.

## 14. Transformer-gate diagnostic (registered 2026-11-24 ~16:45 PST, before these runs)

The §12 transformer gate failed (13.9% at N = 16 at step 5,000 with lr 1e-3). The 400-step `hybrid_middle` sizing run already reached 99.5% at N = 16, so the task and pipeline work. With the user's approval, the all-attention control's learning rate is diagnosed before deciding whether the pilot can proceed.

- Runs: `transformer`, seed 0, the identical §12 gate configuration (5,000 steps, batch 64, 1k warmup, cosine to 10%), validation only, peak lr ∈ {3e-4, 1e-4} (`configs/mqar_gate_lr{3e4,1e4}.yaml`). Both run concurrently on one GPU.
- Rule: a learning rate passes if step-5,000 validation accuracy at N = 16 is ≥ 90% (the §12 gate criterion), with the same chance-loss abort at step 2,000.
- If exactly one passes, it becomes the transformer's learning rate in the pilot. If both pass, the higher one is used, as it is closer to the shared schedule. All GDN and hybrid arms keep lr 1e-3. This is a logged deviation from §12's "same optimizer", restricted to the positive control.
- Then the §12 pure gate runs, followed by the pilot as pre-registered.
- If neither passes: report, and stop before the pilot unless the user decides otherwise.

## 15. Deviation: pilot without the transformer control (decided 2026-11-25 04:4x PST, before the pure gate)

§14 failed: the all-attention transformer stays at ~13% validation accuracy at N = 16 after 5,000 steps at lr 1e-3, 3e-4 and 1e-4. The cause is undiagnosed. With the user's decision ("go ahead", option 1 of three offered), the transformer arm is dropped and the pilot proceeds without a positive control. Learnability is still checked per run by R1, and the 400-step `hybrid_middle` sizing run (99.5% at N = 16) shows that the task and pipeline can be learned.

- **Pure gate (§12.2 step 3), unchanged:** `pure`, `gdn_head_dim` 64, seed 0, `configs/mqar_gate.yaml`, 5,000 steps, validation only; pass iff validation accuracy at N = 8 at step 5,000 is ≥ 90%. If it fails, report and stop.
- **Pilot:** as §12.3 minus the transformer: Arm A (`configs/mqar.yaml`, head width 64) `pure`, `hybrid_early`, `hybrid_middle`, `hybrid_late`; Arm B (`configs/mqar_32.yaml`, head width 32) `pure`, `hybrid_middle`; seeds {0, 1}; 12 runs, two at a time on one GPU (user's one-GPU limit); test evaluation after each final checkpoint. Arms are run under groups `mqar_pilot64` and `mqar_pilot32` (separate raw dirs).
- **Decision rules:** §12.4 unchanged except that R2 cannot be evaluated, so R6's precondition ("the transformer passes R2") cannot be met. If R6 would otherwise apply, the report states "no hybrid reached the 10-point threshold; without a working positive control, a task/budget explanation is not excluded" instead of concluding "no rescue". `scripts/analyze_mqar.py` is adapted only to accept the 12-run set; thresholds and readouts are unchanged.

## 16. Transformer diagnosis (user request 2026-11-25, "diagnose and fix"; runs alongside the pilot, does not change it)

Code checks (CPU): no causal leak in `CausalSelfAttention`; RoPE scores depend only on relative offset (bf16 drift ≤ 0.3%); data, padding and loss masking are shared with the GDN models that learn. No code bug found. Training curve: train answer loss falls from 4.16 to ~3.0 and stalls, i.e. the model narrows the answer to ~2–3 candidate values but cannot bind exactly.

Hypothesis: the all-attention model must learn an induction circuit (previous-token head + matching head) from long, mixed-length contexts; GDN layers get the previous-token step for free from their short convolution. Two 2,000-step diagnostics on the transformer (seed 0, otherwise `mqar_gate.yaml`, validation every 500 steps, stacked on the pilot's GPU):
- **D1 conv:** attention with a GDN-style causal depthwise conv (size 4, SiLU) on q/k/v (`model.attn_conv_size: 4`).
- **D2 short:** unchanged transformer trained on N = 4 only (n_query 4).

Reading: D1 ≥ 90% at N16 → the failure is induction-circuit formation, and a conv-equipped transformer (or a curriculum) is the fix. D2 ≥ 90% at N4 but D1 fails → long-context credit assignment; try a length curriculum. Both fail → deeper problem (precision/init); try fp32 and fewer layers next. Any transformer fix is reported as a changed control (a transformer with a short conv is no longer a plain transformer) and needs the user's approval before entering the pilot.

## 17. Conv-transformer positive control (user decision 2026-11-25 ~05:20 PST, before any run of it)

§16 showed that the plain transformer gets stuck in an elimination shortcut, and that adding a GDN-style short causal depthwise conv (size 4, SiLU) on attention q/k/v fixes it (100% at N = 4 within 1.5k steps). With the user's approval this **conv-transformer** (`model.attn_conv_size: 4` on all 8 attention layers; everything else as the §12 transformer) replaces the failed plain transformer as the positive control. The hybrids keep plain attention, unchanged.
- **Gate:** §12.2 step 2 rule unchanged: seed 0, `configs/mqar_tconv_gate.yaml`, 5,000 steps, validation only; pass iff validation N16 ≥ 90% at step 5,000.
- **If it passes:** two pilot runs (seeds 0, 1; `configs/mqar_tconv.yaml`, 20k steps, test eval after final) are appended to the pilot queue as Arm A's `transformer`, so the §12 14-run set and rules R1–R6 apply as written, with the transformer being the conv variant. Reported as such ("transformer + short conv"), never as a plain transformer.
- **If it fails:** pilot continues per §15 (no transformer).
- Scheduling: the gate takes the next free slot on GPU 5; at most 2 jobs on the GPU in total; `--min-free-mib 25000` because the conv-transformer needs ~21 GB.

## 18. Pivot: capacity sweep + short comparison (user decision 2026-11-25 ~05:30 PST, before any run of it)

**Why.** The pure gate (§15) showed 64-dim pure GDN at 98% validation accuracy at N = 256 after 5k steps, so the §12 Arm A cannot show a hybrid advantage (R3 "load too low" is near-certain). With the deadline, the user stopped the §12/§17 pilot (pilot64 pure_s0 at ~4.5k/20k and hybrid_middle_s0 at ~3k/20k were killed; no test evaluation was run, their partial checkpoints are not used) and chose this shorter design. The §12 data, validation/test sets, model sizes and optimizer are unchanged; runs are 5,000 steps (`mqar_gate.yaml` schedule).

**Step 1: capacity sweep (validation only).** `pure`, seed 0, GDN key head width d_k ∈ {32, 16, 8} (value width fixed at 64, as in `mqar_32.yaml`), 5,000 steps, no chance-loss abort. Run alongside the §17 conv-transformer gate (positive control, unchanged rule: val N16 ≥ 90% at step 5,000).
**Width rule (fixed now):** a width is *eligible* if pure's step-5,000 validation accuracy at N = 8 is ≥ 90% (learnable) and at N = 256 is < 90% of its own N = 8 accuracy (degrades; the §12 R3 criterion). Choose the **largest eligible width** (least intervention). If none is eligible: stop, report, and propose raising N beyond 256 (needs a vocabulary change); no step 2.

**Step 2: comparison (test set).** At the chosen width: `pure` vs `hybrid_middle`, seeds {0, 1, 2}, 5,000 steps, test evaluation after the final checkpoint (`scripts/evaluate_mqar.py`, fixed §12 test set). Readout per seed: hybrid − pure test query accuracy at N = 128 and N = 256 (pp), plus full load curves.
**Decision rules (fixed now):**
- **Separation:** hybrid ≥ pure + 10 pp at N = 128 or at N = 256 (same N in all seeds) in all 3 seeds.
- **Inconclusive:** the 10-pp threshold is met in 1 or 2 seeds → propose more seeds.
- **No rescue:** met in no seed, *and* the conv-transformer passed its gate (control works) → one middle attention layer does not rescue GDN capacity at this scale. If the conv-transformer failed, say only "no hybrid advantage observed; control did not pass".
- Any run with test N = 8 accuracy < 90% is a learnability failure, reported and excluded from the decision (R1).
Descriptive only: load curves, the conv-transformer's validation curve. Three seeds, no significance tests.

## 19. Confirmatory comparison at GDN key width 8 (pre-registered 2026-11-25 ~08:55 PST, before any width-8 hybrid run)

**Motivation.** §18 step 2 was inconclusive: hybrid − pure at N256 was +5.0 / −20.1 / +20.1 pp over 3 seeds, and pure k16 was still improving at 5k steps, which mixes learning speed with capacity. In the §18 sweep (one seed, validation), pure k8 was flat from 4k to 5k steps (N128 45.0 → 48.2%) with large headroom. A hybrid gain there measures rescue of a saturated memory. This departs from the §18 width rule (largest eligible width). The choice is made now, before any hybrid run at width 8. The user approved up to 2 GPUs.

**Runs.** `pure` and `hybrid_middle`, GDN key width 8 (value width 64), seeds 0–7 (init seed = data seed, so each pair sees identical data), 10,000 steps (`configs/mqar_conf_k8.yaml`: the §18 recipe with steps 10,000; warmup 1,000, cosine), validation every 1,000 steps, test evaluation after the final checkpoint. 16 runs. Positive-control reference: the §17 conv-transformer gate checkpoint (5k steps) evaluated once on the test set (it has no GDN layers, so width does not apply).

**Primary (fixed now).** Per seed d = hybrid − pure test query accuracy at N = 128 (pp). Report mean, 95% t-CI over the 8 seeds and an exact two-sided sign-flip p.
- **Rescue:** CI lower bound > 0 *and* mean ≥ 10 pp.
- **No rescue:** CI upper bound < 10 pp (an advantage of ≥ 10 pp is excluded).
- **Inconclusive:** otherwise; report the CI.
- R1: a run with test N8 < 90% is a learnability failure. Its seed pair is excluded and reported. If fewer than 6 pairs remain, report descriptively only.
**Secondary:** the same statistics at N = 256 and N = 64; load curves; a convergence check (change in validation N128 accuracy from step 5k to 10k per run, flagged if > 5 pp). Not used for the decision.

## 20. Confound check: hybrid with a short conv on its attention layer (pre-registered 2026-11-26 ~01:45 PST, before any run of it)

**Motivation.** §16/§17 showed that attention without a short causal conv falls into an elimination shortcut on MQAR, and that adding the conv fixes it. In §19 the hybrid's single attention layer had no conv (`attn_conv_size: 0`), so §19's NO RESCUE may measure a handicapped attention layer. The GDN layers before it have their own convs, which may make up for it, but this was not tested. The user approved running this ("run these steps do until you get something novel and interesting").

**Runs.** `hybrid_middle` with `model.attn_conv_size: 4` (conv on q/k/v of layer 4 only; everything else identical to §19: GDN key width 8, 10k steps, same data seeds), seeds 0–7, test evaluation after the final checkpoint. Config `configs/mqar_conf_k8_aconv.yaml`, group `mqar_conf_k8_aconv`. **The comparison arm is the existing §19 pure runs** (same seeds and data, so pairs remain matched). 8 new runs.

**Primary (fixed now).** Identical to §19: per seed d = hybrid+conv − pure test accuracy at N = 128; mean, 95% t-CI, exact sign-flip p; RESCUE / NO RESCUE / INCONCLUSIVE with the same thresholds; R1 exclusion as in §19.
**Secondary (fixed now).** (a) hybrid+conv − plain hybrid (§19) at N128, same statistics: does the conv change the hybrid? (b) The count of "stalled" hybrid runs (test N128 < 40%), §19 plain vs §20 conv (descriptive; §19 had 3/8). (c) Same convergence flag as §19.
**Reading.** If RESCUE: the §19 negative was caused by the attention layer's missing conv, and the reported finding is "a hybrid's attention layer needs a short conv to add recall capacity". If NO RESCUE: §19's verdict holds without the confound.

## 21. Mechanism probe (exploratory, added 2026-11-26 ~03:00 PST after §19 results; not pre-registered)

`scripts/probe_attention.py`: per final checkpoint and N ∈ {32, 128}, 256 fresh prompts (not the test set). It records accuracy, accuracy with the attention layer's output zeroed (hybrids) or layer 4's GDN mixer zeroed (pure, matched control), and per-head attention from each '->' to the bound value and key tokens. Purpose: decide whether the hybrid's attention layer performs retrieval at all. Applied to §19 and, when finished, to §20. All readings are labelled exploratory.

## 22. What decides whether the attention layer is recruited? (pre-registered 2026-11-26 ~03:40 PST, before any §22 run)

**Motivation.** §21: in the plain hybrid (no conv on attention), the attention layer was never used (0/8 seeds). §20, partial at 5k steps (validation only, seen before writing this): with a short conv on the attention layer, 2 of 6 seeds jumped abruptly to ≈ 100% at N256 (one by step 1k, one between 2k and 4k), and the rest look GDN-like. Recruitment looks like an all-or-nothing event at a random time. This study measures its probability under three levers, with many short runs.

**Hypotheses.**
- H-comp (competition): a stronger recurrent path makes recruitment *less* likely, because the GDN layers absorb the gradient first.
- H-press (pressure): training only on loads the GDN cannot handle (N ∈ {64, 128, 256}) makes recruitment *more* likely.
- H-conv: without the short conv, recruitment stays rare even under pressure.

**Conditions** (all `hybrid_middle`, attention at layer 4, 5,000 steps, warmup 1,000, cosine, validation every 500 steps, no test evaluation). Seeds 10–19 (new seeds, never used before; within a seed all conditions share the data stream where the mix allows):
- A: conv, GDN key width 8, full mix N ∈ {4..256} (the §20 recipe at 5k steps). Baseline.
- B: conv, key width 64, full mix. Tests H-comp (B < A).
- C: conv, key width 8, N ∈ {64, 128, 256}. Tests H-press (C > A).
- D: no conv, key width 8, N ∈ {64, 128, 256}. Tests H-conv (D < C).
40 runs, `configs/rec/*.yaml`, `configs/rec_jobs.json`.

**Outcome (fixed now).** A run is *recruited* if zeroing its attention layer's output lowers its accuracy at N = 128 by ≥ 20 pp on the §21 probe (256 fresh prompts, final checkpoint). This does not depend on GDN capacity, so it works for B too. Secondary: the attention top-1 hit rate on the bound value token (from the §21 probe); for A, C and D, the onset step (first validation step with N128 accuracy ≥ 90%).
**Tests (fixed now).** Recruitment counts out of 10 per condition. One-sided Fisher exact tests for the three directional contrasts B < A, C > A, D < C, each at α = 0.05, Holm-corrected across the three. Effect reported as the difference in proportions with a Newcombe 95% CI. Also descriptive: §19 (0/8) and §20 (x/8 at 10k), which ran with different seeds and step counts and are not pooled.
**Reading.** A contrast that passes supports its hypothesis. One that does not is reported as "not shown at n = 10", never as evidence of no effect. If A recruits 0/10 or 10/10, then B < A or C > A respectively cannot be shown; report that as a ceiling or floor.

### 22 — result (2026-11-26 ~11:40 PST), see EXPERIMENT_LOG
Recruited: A 4/10, B 0/10, C 0/10, D 0/10. B < A: Fisher p = 0.043 (one-sided), Holm 0.13 → *not shown* under the pre-registered correction. C and D: every run stayed at chance at all N (training on N ≥ 64 alone is unlearnable at 5k steps), so C > A and D < C are floor-limited and uninformative, not evidence against H-press or H-conv.

## 23. Mechanism prediction and competition dose-response (pre-registered 2026-11-26 ~11:45 PST, before any §23 run)

**Observation that motivates it (exploratory, `scripts/probe_offsets.py`).** In all 8 fully recruited conv-4 hybrids (§20 seeds 2, 3, 4, 6; §22-A seeds 11, 13, 14), the retrieval heads put 81–98% of their attention on the token at offset +2 (';') or +3 (next 'M') after the bound key, never on the value token itself. With a size-4 causal conv, those are exactly the positions whose conv window holds both the key and the value. Hypothesis H-fuse: the short conv fuses each key-value pair into a single position, and the attention layer does one-hop lookup on that fused token.

**E (mechanism prediction).** Conv size 2 (window [t−1, t]), GDN key width 8, full mix, seeds 20–29, 5k steps, the §22 recipe otherwise. Under H-fuse, the only position whose conv window holds both key and value is the value token (offset +1). Prediction (fixed now): in every recruited E run (§22 criterion: attention-zeroing drop at N128 ≥ 20 pp), each retrieval head (mass ≥ 0.5 on a single offset in 0..3) has modal offset **+1**, and no retrieval head sits at +2 or +3. H-fuse is **supported** if ≥ 2 E runs are recruited and all their retrieval heads sit at +1. It is **refuted** if any recruited E run has a retrieval head at +2 or +3. If fewer than 2 runs are recruited, the prediction is untested.

**F (competition dose-response).** Conv size 4, GDN key width 16 and 32, seeds 20–29 (5k steps). Combined with §22 A (width 8) and B (width 64), recruitment vs key width ∈ {8, 16, 32, 64}. Test (fixed now): one-sided Cochran–Armitage trend test for decreasing recruitment over log2 width (scores 3, 4, 5, 6), α = 0.05. Recruitment uses the §22 criterion. Reported alongside: GDN-alone onset (first validation step with N128 ≥ 90%).
30 runs, `configs/rec2_jobs.json`. Not corrected jointly with §22 (separate pre-registration).

### 23 — result (2026-11-26 ~15:30 PST)
E: SUPPORTED (2/10 recruited; both retrieval heads at +1, mass 0.89/0.90; none at +2/+3). F: SUPPORTED (4/10, 0/10, 0/10, 0/10 over width 8/16/32/64; Cochran–Armitage z = −2.83, p = 0.0023).

## 24. Recruitment over training time, and a competition intervention (pre-registered 2026-11-26 ~16:00 PST, before any §24 run; user: "push further")

**Motivation.** §22/§23 suggest the recurrent path competes with the attention layer: recruitment falls with GDN width (p = 0.0023). If so, giving attention a head start should raise recruitment. Separately, the 5k-step rates are lower bounds (§20 seed 4 recruited at about 6k steps).

**Intervention.** `train.freeze_gdn_steps: 2000`: for the first 2,000 steps, the gradients of all GDN token-mixer parameters are discarded before clipping and the optimizer step. Those parameters then get no update and no weight decay; embeddings, MLPs, norms and the attention layer train normally. Verified on GPU: after 3 steps, all 91 GDN mixer tensors are bit-identical and attention parameters changed. From step 2,000 everything trains. The LR schedule is unchanged.

**Runs** (conv-4 attention at layer 4, full N mix, validation every 500 steps, no test eval):
- R: GDN key width 8, 10k steps, seeds 30–45 (16 new seeds).
- G: as R with `freeze_gdn_steps: 2000`, same seeds (so R and G pairs share data and init).
- G64: GDN key width 64, 5k steps, freeze 2,000, seeds 10–19 (pairs with §22-B, which recruited 0/10).
42 runs; `configs/rec3_jobs.json`.

**Outcome.** Recruited = attention-zeroing drop at N128 ≥ 20 pp on the §21 probe (final checkpoint), as before.
**Tests (fixed now).**
- P2 (primary): G > R, exact one-sided McNemar (binomial on discordant seed pairs), α = 0.05.
- P3: G64 > §22-B, one-sided Fisher exact, α = 0.05.
- Holm over P2 and P3.
**Descriptive (fixed now).** R's recruitment rate at 10k with a Wilson 95% CI. The cumulative fraction of R and G runs recruited by each validation step, using validation N256 ≥ 90% as the per-step marker (valid at width 8 only, where no non-recruited run exceeded 70% at N256); the marker is checked against the final probe. For G, whether recruitment happens during the freeze (onset ≤ 2,000) or after.
**Reading.** P2 supports "competition with the recurrent path limits recruitment, and delaying it helps". If P3 also holds, a head start overcomes even a strong GDN. If neither holds, the competition account is weakened: it predicted both.

## 25. Mirror intervention: freeze the attention, not the GDN (pre-registered 2026-11-27 ~04:00 PST, before any §25 run; user: "do all cheap runs first ... we dont want to waste gpu hours")

**Question.** The race account (`reports/RESEARCH_AGENDA.md`, H4) predicts that delaying the *attention* path lowers recruitment. The rival account says the attention circuit is just hard to find, and it predicts no fall.

**Intervention.** `train.freeze_attn_steps: F`: the attention mixer's gradients are discarded for the first F steps (q/k/v/o projections and the q/k/v conv). The mechanism is the same as §24's GDN freeze.
- To remove the "less training time" confound, total steps are 5000 + F, so attention gets the same 5000 trainable steps as §22-A.
- The cosine LR schedule stretches to the longer run. Longer training raised recruitment in §24 (R at 10k vs A at 5k), so this biases *against* H4.

**Runs** (k8, conv-4, layer 4, full N mix, validation every 500 steps, no test eval; `configs/rec4_jobs.json`):
- FA1000: F = 1000, 6000 steps, seeds 10–19.
- FA2000: F = 2000, 7000 steps, seeds 10–19.
- GDN-off: `freeze_gdn_steps: 5000`, meaning the GDN stays at its random initialisation for the whole run. 5000 steps, seeds 10–14. This is the "no competitor" upper bound; 5 seeds were chosen to save compute.
- Control: §22-A (F = 0, seeds 10–19, 4/10 recruited), reused rather than rerun.

**Outcome.** Recruited = attention-zeroing drop at N128 ≥ 20 pp on the §21 probe (final checkpoint).
**Tests (fixed now).**
- Q1 (primary): recruitment decreases over F ∈ {0, 1000, 2000}. One-sided Cochran–Armitage trend test (scores 0, 1, 2), α = 0.05.
- Q2: GDN-off > A, one-sided Fisher exact.
- Holm over Q1 and Q2.
- Descriptive: whether the GDN-off arm recruits at least 4/5.
**Reading.**
- Q1 holds: the mirror prediction of the race account holds. This goes beyond Shen et al., who test only the GDN-side head start.
- Q1 fails while GDN-off recruits: attention is learnable without a competitor, but a delay doesn't hurt it. The race account then needs revising, for example to "the GDN's early lead locks in, but the attention's early lead doesn't matter".
- GDN-off fails to recruit: the attention circuit itself is hard to learn in this setup, and the competition story is at best partial.

## 26. Where does the lottery live: initialisation or data order? (pre-registered 2026-11-27 ~04:00 PST, before any §26 run)

**Design.** Swap test on §22-A seeds with known outcomes: recruited {11, 13}, dormant {12, 15}.
- Train every (init seed, data seed) pair in {11, 13, 12, 15}², giving 16 runs (`configs/rec/V2_swap.yaml`, identical to A plus snapshots).
- The 4 diagonal runs repeat A exactly and test whether reruns reproduce the outcome.
- `seed` controls initialisation and all other RNG. `data_seed` controls the training stream. In A both were equal.
- Model-only snapshots are saved at steps 250, 500, 750, 1000, 1500, 2000 and 3000.

**Outcome.** As in §25.

**Decision rules (fixed now).**
- *Reproducibility:* if fewer than 4/4 diagonal reruns match A's outcome, the outcome is not reproducible at a fixed (init, data) pair, so run-to-run nondeterminism is part of the lottery. Report this first, because it limits the readings below.
- *Init-determined:* the outcome matches the init seed's A-outcome in ≥ 11 of the 12 off-diagonal runs.
- *Data-determined:* the outcome matches the data seed's A-outcome in ≥ 11 of 12.
- *Otherwise:* mixed, or an interaction.
- Exact binomial p-values against 0.5 are reported for both.

**Early prediction (exploratory, because n is small).**
- For each snapshot, compute the maximum over heads of attention mass at key offset +2/+3, and the attention-ablation drop at N128.
- Report the AUC for final recruitment at each step, over the 16 V2 runs. The A runs have no snapshots.
- Flag as "promising" if AUC ≥ 0.8 at step 1000.
- Baseline from existing logs, at zero GPU cost: validation N128 accuracy predicts recruitment among the 28 k8 conv runs with AUC 0.64 at step 1000 and 0.83 at step 3000.

**Compute audit (2026-11-27).**
- §24's last G64 runs are pre-registered (n = 10), so they are kept.
- Dropped from the agenda's first draft:
  - The V2 5×5 grid (25 runs) was replaced by this 16-run swap test.
  - V3's 20 fresh prediction seeds were replaced by snapshots on V2 runs.
  - V1's F = 0 arm reuses A.
- Total: 41 runs, about 5–6 GPU-hours of wall time on 2 GPUs.

### §24 result (readout 2026-11-27 04:45 PST, as pre-registered; `results/rec3/summary.md`)
- **P2 SUPPORTED.**
  - G recruited 16/16 and R 7/16.
  - Discordant pairs: 9 recruited only with the freeze, 0 only without it.
  - Exact McNemar one-sided p = 0.0020, Holm 0.0039.
- **P3 NOT SHOWN.** G64 recruited 1/10 (seed 12, onset 3.5k) vs §22-B 0/10. Fisher one-sided p = 0.50.
- **Descriptive.**
  - R recruits 44% at 10k steps (Wilson CI 23–67%), and its last recruit came at 7k steps.
  - G recruits during the freeze in 13/16 runs (onset at or before 2k steps).
  - The validation marker agrees with the probe in 100% of the k8 runs.
- **Reading.**
  - At k8, a head start makes recruitment near-certain, which replicates Shen et al.'s freeze recipe at the seed level.
  - At k64 the same 2k-step head start does not overcome a strong GDN. During the freeze the GDN is fixed at its random initialisation in both widths, yet k8 recruits within 2k steps in 13/16 runs and k64 in 0/10.
  - So the wider GDN suppresses recruitment even when untrained. Its random-feature state may let the MLPs make enough progress on their own that attention gets little gradient. This is not yet tested; §25's GDN-off arm (k8) is the matching no-competitor reference.

### §25 result (readout 2026-11-27 13:00 PST, as pre-registered; `results/rec4/summary.md`)
- **Q1 SUPPORTED.** Recruitment falls as the attention freeze gets longer, even with the trainable steps matched:

  | arm | recruited |
  |---|---|
  | A (F = 0) | 4/10 |
  | FA1000 | 1/10 |
  | FA2000 | 0/10 |

  Trend z = −2.40, one-sided p = 0.0082, Holm 0.016.
- **Q2 SUPPORTED.** With the GDN frozen at its random initialisation for the whole run, recruitment is 5/5 vs A's 4/10. Fisher one-sided p = 0.042, Holm 0.042.
- **Reading.** Both predictions of the race account hold. With no trainable competitor, attention is always learned. Delaying attention by 1–2k steps, so the GDN gets the lead, almost always leaves it dormant. Shen et al. test only the GDN-side head start, so the mirror result is new.

### §26 result (as pre-registered)
- **Reproducibility FAILS: 3/4.**
  - A's seed 11 recruited; its exact rerun (V2 s11_d11) did not.
  - The configuration is identical except for `snapshot_steps`, which consumes no RNG.
  - The training losses agree to about 1e-5 at step 50 and drift by about 1e-3 by step 200. This is GPU floating-point nondeterminism (Triton/fla kernels, bf16 autocast).
- **Off-diagonal runs:** they match the init seed's A outcome in 7/12 (p = 0.39) and the data seed's in 5/12 (p = 0.81). **Verdict: MIXED / INTERACTION.**
- **V2 base rate:** 2/16 recruited (both with init 13, using data 12 and 13).
- **Reading.**
  - Bit-level numerical noise is enough to flip the outcome, so at a fixed seed the outcome is not determined.
  - The "seed lottery" is better described as a genuinely stochastic, chaotic bifurcation. The right object is the recruitment *probability* per configuration, not a property of a seed.
  - Whether seeds carry any propensity at all is tested in §27.
- **Early prediction (exploratory, only 2 positives, so the AUCs are very noisy):**

  | step | AUC, max head mass at +2/+3 |
  |---|---|
  | 1000 | 0.61 |
  | 2000 | 0.82 |
  | 3000 | 0.96 |

  The ablation-drop AUC lags behind. Not "promising" by the pre-registered step-1000 rule.
- **Gates (agenda §4):** V1 supports the race, so the medium tier is unlocked. V3 branching was gated on reproducibility, so it is replaced by §27.

## 27. Do seeds carry a recruitment propensity? (pre-registered 2026-11-27 ~13:10 PST, before any §27 run)

**Motivation.** §26 shows that identical (init, data) runs can differ. If GPU nondeterminism alone decides the outcome, then reruns of different seeds recruit at the same rate.

**Runs.** 8 reruns each of (init 13, data 13), which recruited in A and in V2, and (init 12, data 12), which recruited in neither. That is 16 runs with the V2 config (`configs/rec5_jobs.json`). The reruns differ only in GPU nondeterminism and in which GPU and co-runners they get.

**Test (fixed now).** Fisher exact two-sided on the recruitment rate, seed 13 vs seed 12, using new reruns only, α = 0.05.
- p < 0.05: seeds carry a propensity, meaning the outcome is partly set by init/data and partly by noise. Report both rates with Wilson CIs.
- p ≥ 0.05: no propensity detected at this n. Report the CIs, because a modest propensity cannot be excluded.

**Descriptive.** The pooled rerun recruitment rate, compared with the k8 5k-step pool (A + V2).

### §27 result (readout 2026-11-28 05:10 PST; `results/rec5_summary.md`)
- **As pre-registered:** seed 13 recruited 8/8 reruns (Wilson CI 68–100%) and seed 12 0/8 (CI 0–32%). Fisher two-sided p = 0.0002, so PROPENSITY.
- **Deviation, found after the readout: the reruns are not independent.** Many reruns are bit-identical; for example, the step-1000 and step-5000 losses are equal to all printed digits.
  - Distinct trajectories, judged by the logged losses at steps 1000 and 5000: seed 13 has 6 (all recruited) and seed 12 has 3 (none recruited).
  - Fisher on distinct trajectories: 6/6 vs 0/3, two-sided p = 0.012 (1/84). The conclusion stands, but the pre-registered p overstates the evidence.
  - Nondeterminism produces a few discrete paths, not continuous noise. This fits run-dependent kernel/autotune choices or reduction orders, not atomics. The cause was not verified.
- **Reading.**
  - The outcome is not pure chaos. A given (init, data) pair sets a recruitment probability: near 1 for seed 13, near 0 for seed 12, and intermediate for seed 11, which recruited in A but not in its V2 rerun.
  - Numerical noise matters only for seeds near the boundary. The configuration sets the population rate, the seed tilts it, and noise decides the borderline cases.
- **Early prediction (exploratory):** pooled V2 + §27 AUC is 0.93 at step 1000. This is inflated, because the 16 reruns are duplicated trajectories of two seeds with opposite outcomes, so the AUC partly recognises the seed. It is not evidence for a general early-warning signal.

## 28. Two attention layers (V5; pre-registered 2026-11-28 ~05:30 PST, before any §28 run; user: "write a progress report and continue", one GPU)

**Question.** Real hybrids have several attention layers. Under the race account, does a second attention layer make recruitment reliable?

**Runs.** Arch `multi_4_6`: §22-A (k8, conv-4 attention, 5k steps) with attention at layers 4 *and* 6. Seeds 10–19, 10 runs (`configs/rec6_jobs.json`). Control: §22-A, the same seeds with layer 4 only, 4/10 recruited.
- Caveat: the second attention layer replaces a GDN layer, so the recurrent competitor also shrinks from 7 to 6 GDN layers. The comparison is "1 vs 2 attention layers at a fixed depth", which is how real hybrids trade layers.

**Outcome.** Recruited = zeroing *all* attention layers drops N128 accuracy by ≥ 20 pp (§21 probe). Each layer's own ablation drop is also recorded.

**Tests (fixed now).**
- R1 (primary): multi > A, one-sided Fisher exact, α = 0.05.
- Descriptive:
  - Which layer carries retrieval (single-layer drop ≥ 20 pp).
  - Whether the two layers are redundant: each alone ≤ 5 pp, but both together ≥ 20 pp.
  - Comparison with the independent-race prediction 1 − (1 − 0.4)² = 0.64.

**Reading.**
- R1 holds: more attention layers raise the recruitment rate, so practical hybrids with several layers are less exposed to the lottery.
- R1 fails: the race is decided against attention as a whole, not per layer. Even multi-layer hybrids would then be exposed, and the claim generalises more strongly.

**Result (2026-11-28 09:10 PST; `results/rec6_summary.md`).** **R1 NOT SUPPORTED.**
- Multi recruited 4/10, the same as A's 4/10 (one-sided Fisher p = 0.68), and well below the independent-race prediction of 64%.
- Descriptive:
  - Retrieval is carried by exactly one layer in every recruited run: L4 in 1 run (seed 11) and L6 in 3 (seeds 13, 14, 16).
  - Redundant runs: 0. The other layer's own ablation drop is ≤ 1.6 pp in every recruited run.
  - Seed 16 is partial: L6 alone costs 59 pp, while both layers together cost 98.
- Exploratory: the recruiting seeds largely match A ({11, 13, 14, 16} vs A's {11, 13, 14, 18}; the outcome agrees for 8/10 seeds), even though seed 13 recruits through a different layer.
- Reading: the race is won or lost by attention as a whole, and within attention it is winner-take-all. A second layer gives no extra chance of recruitment. This supports the "fails" branch above: multi-layer hybrids remain exposed. Caveat: two layers at one depth, n = 10.

## 29. Does an untrained wide GDN block recruitment? (pre-registered 2026-11-28 ~05:45 PST, before any §29 run)

**Motivation.** In §24, during the 2k-step GDN freeze, k8 recruited in 13/16 runs and k64 in 0/10, although both GDNs were random and frozen. In §25, k8 with the GDN frozen for the whole run recruited 5/5.

**Runs.** §22-B (k64, conv-4, 5k steps) with `freeze_gdn_steps: 5000`, so the GDN is never trained. Seeds 10–14, 5 runs (`configs/rec7_jobs.json`).

**Test (fixed now).** S1: one-sided Fisher, k8 GDN-off (5/5, §25) > k64 GDN-off.
- S1 holds, or k64 GDN-off ≤ 2/5: an *untrained* wide GDN still suppresses recruitment. The competitor is then not only the trained GDN. Candidates are the random-feature recurrent state that the MLPs can exploit, or the wider block changing optimisation; neither is tested here.
- k64 GDN-off ≥ 4/5: the k64 suppression requires a GDN that trains. The §24 k64 result then means a 2k-step lead is too short against a fast-learning wide GDN.
- 3/5: inconclusive.

**Result (2026-11-28 14:03 PST; `results/rec7_summary.md`).** **S1 SUPPORTED.**
- k64 GDN-off recruited 1/5 (seed 12), vs k8 GDN-off 5/5; one-sided Fisher p = 0.024. An *untrained* wide GDN still suppresses recruitment.
- Exploratory follow-up (probe accuracy at N128 with attention zeroed, from `results/probe/rec4.csv` and `rec7.csv`):
  - k8 GDN-off: 0.2–2% in all 5 runs. A frozen random k8 GDN gives no usable memory.
  - k64 GDN-off: 63–87% in the 4 runs that did not recruit (seed 12, which recruited, was at 5%).
  - So the rest of the network (embeddings, MLPs and the projections feeding the frozen block) learns to *use* a fixed random 64-wide delta-rule memory. "Untrained" k64 is still a working competitor.
- Reading: this resolves the claim-6 puzzle in favour of the first candidate above, the random-feature recurrent state. The race is between attention and whatever memory the recurrent path can provide, and capacity matters even when the GDN weights are random. The race account doesn't need a capacity term separate from "learning speed": a wider random memory is simply usable sooner.
- Caveats: n = 5. The mechanism reading is exploratory, not pre-registered.

## 30. Does the race generalise beyond GDN? (V4 stage 1; pre-registered 2026-11-28 ~06:30 PST, before any §30 run)

**Change from the agenda.** Mamba2 needs the `mamba_ssm` CUDA package, which is not installed, and fla falls back to a pure-PyTorch path that runs out of memory. We use **GLA** (gated linear attention, Yang et al. 2024) instead. Like Mamba2, it is an additive gated linear RNN with no delta rule, and fla has native kernels for it. fla's GLA kernels need a key width ≥ 16, so GLA runs at k16. Plain **DeltaNet** (delta rule, no gate) runs at k8. All other settings are §22-A: conv-4 attention at layer 4, 5k steps.
- Smoke test on GPU: both build and train with finite losses. DeltaNet mixer: 150k parameters per layer, vs GDN's 216k.

**Runs.** Seeds 10–17 for each mixer, 16 runs (`configs/rec8_jobs.json`).

**Outcome.** As in §22: recruited = attention-zeroing drop at N128 ≥ 20 pp.

**Pre-registered descriptions and decision rules (no significance test at stage 1).**
- For each mixer: the recruitment rate with a Wilson CI, and *bimodality*, meaning the fraction of runs with a drop ≤ 5 pp or ≥ 50 pp.
- "Race-like regime present": at least 1 recruited and at least 1 dormant run, and ≥ 80% of runs bimodal.
- **Stage 2 (a freeze test like §24, 8 seeds per mixer)** runs only for a mixer that shows the race-like regime, or one that shows 0/8. For 0/8, the freeze then tests whether attention can win at all against that mixer.
- 8/8 recruited means attention reliably wins against that mixer, and stage 2 is skipped.

**Stage 1 result (2026-11-28 18:50 PST; `results/rec8_summary.md`).**
- DeltaNet k8 recruited 0/8; GLA k16 recruited 0/8. Every run is bimodal (all drops ≤ 1 pp). Neither mixer shows the race-like regime. Both are 0/8, so **stage 2 runs for both**, per the gate.
- Descriptive: N128 accuracy of the full model (attention unused):
  - GLA k16: 0.89–0.97. A strong competitor; it nearly solves N128 on its own.
  - DeltaNet k8: 0.33–0.57. Weaker than GDN k8, yet attention is still never recruited, whereas GDN k8 recruits 4/10.
  - Under a pure "faster learner wins" race, a weaker competitor should lose to attention *more* often. DeltaNet k8 is therefore a challenge to the race account, unless DeltaNet's early learning is fast even though its final accuracy is low. Stage 2 helps separate these.

### §30 stage 2 (pre-registered 2026-11-28 ~19:00 PST, before any stage-2 run)
**Runs.** The stage-1 config for each mixer with `freeze_gdn_steps: 2000` (which freezes every non-attention mixer): 5k steps, as G64 in §24. Seeds 10–17, 16 runs (`configs/rec9_jobs.json`). Controls: the stage-1 runs with the same seeds (paired).

**Tests (fixed now).**
- T1 (per mixer): freeze > no-freeze, exact one-sided McNemar on the 8 seed pairs. Holm over the 2 mixers.
  - With every control at 0/8, this is equivalent to "freeze recruits in ≥ 5/8" (p = 1/32 = 0.031 raw).
- Descriptive:
  - The recruitment rate with a Wilson CI.
  - N128 accuracy with attention zeroed.

**Reading.**
- DeltaNet T1 holds: attention can win if given a lead, so DeltaNet's 0/8 reflects a fast-early competitor. Consistent with the race.
- DeltaNet freeze recruits 0/8: attention cannot win against plain DeltaNet even with a 2k-step lead, so something other than the race (for example the missing gate, or optimisation) blocks it. **This would count against the generality of the race account.**
- GLA: either outcome is informative. With §29 in mind, a strong random-feature memory may block attention even while frozen, so T1 failing for GLA would replicate the k64 pattern, not contradict the race.

**Stage 2 result (2026-11-29 ~00:30 PST; `results/rec9_summary.md`).**
- **GLA k16: T1 SUPPORTED.** Freeze recruited 8/8 vs control 0/8; discordant pairs 8:0; McNemar p = 0.0039, Holm 0.0078.
  - Seed 16 is partial (drop 46 pp).
  - With attention zeroed, the frozen-then-trained GLA models score 1–2%. Once attention wins, GLA contributes nothing to retrieval.
  - This is the race in its cleanest form: GLA wins 8/8 without a lead and loses 8/8 with a 2k-step lead.
- **DeltaNet k8: T1 NOT SUPPORTED.** Freeze recruited 0/8, every drop ≤ 0.3 pp, and full-model N128 accuracy is 0.19–0.58.
  - Attention does not form even while DeltaNet is frozen at random weights. Under GDN k8 the same freeze let it form in 13/16 runs (§24).
  - Per the pre-registered reading, this **counts against the generality of the race account**: against plain DeltaNet, something other than a learning race blocks attention.

## 31. Is DeltaNet's block an output-scale artefact? (pre-registered 2026-12-01 ~18:30 PST, before any §31 run)

**Exploratory diagnostic that motivates this** (seed 10, at init, N128 prompts; `scratchpad/init_norms.py`):

| mixer | recurrent output / residual RMS | attention grad norm |
|---|---|---|
| GDN k8 | 0.012 | 0.44 |
| GLA k16 | 0.010 | 0.61 |
| GDN k64 | 0.008 | 0.68 |
| DeltaNet k8 | **0.079** | **0.085** |

- All mixers share the same `o_proj` initialisation. GDN and GLA pass their output through an output gate that starts near zero; plain DeltaNet has no gate. So its random output is about 7× larger, and attention receives a gradient 5–8× smaller.
- Hypothesis: against DeltaNet, attention is starved by noise from an ungated random mixer, not out-raced.

**Change.** New option `model.recurrent_out_scale`, which multiplies the recurrent mixers' `o_proj` weights after the global init. Default 1.0 leaves all earlier runs unchanged.
- At 0.15, DeltaNet's output ratio becomes 0.012, matching GDN, and the attention gradient becomes 0.59.

**Runs.** DeltaNet k8 with scale 0.15, seeds 10–17, 16 runs (`configs/rec10_jobs.json`), in two arms:
- S-F: with the 2k-step freeze.
- S: without the freeze.

**Tests (fixed now).**
- U1 (primary): S-F > §30 DeltaNet freeze (0/8), exact one-sided McNemar on seed pairs, α = 0.05. This needs ≥ 5/8.
- U2 (secondary, Holm with U1): S > §30 DeltaNet no-freeze (0/8), same test.

**Reading.**
- U1 holds: DeltaNet's block was output-scale interference, an artefact of the missing gate at init. The race account is then restored for DeltaNet, with a qualifier: a competitor can block attention through *noise* as well as by learning.
- U1 fails: the block is not explained by output scale, and DeltaNet remains a counterexample to the race account.
- U2 is descriptive of the race once interference is removed. With a weaker competitor than GDN, the race predicts a rate ≥ GDN k8's 4/10.

**Result (2026-12-01 22:45 PST; `results/rec10_summary.md`).** **U1 NOT SUPPORTED; U2 NOT SUPPORTED.**
- U1: scaled DeltaNet with the freeze recruited 3/8 (seeds 13, 14, 17; each about a 98 pp drop), vs 0/8 unscaled. Discordant 3:0; McNemar p = 0.125, Holm 0.25.
- U2: scaled DeltaNet without the freeze recruited 0/8 vs 0/8. Full-model N128 accuracy 0.27–0.48, with attention unused.
- Per the pre-registered reading, the block is **not explained by output scale**, and DeltaNet remains a counterexample to the race account.
- Exploratory, not a test: the direction is consistent with output scale contributing *partly* (0 → 3/8 with the freeze), but n = 8 cannot separate a partial effect from noise.
- U2 stands regardless of U1. Even with interference removed and with a competitor weaker than GDN at N128, attention never wins without a head start. GDN k8 recruits 4/10.
- Compute note: the U2 arm should have been gated on U1 (logged in `EXPERIMENT_LOG.md`).

## 32. Clean early-warning test (V3; pre-registered 2026-12-01 ~23:10 PST, before any §32 run; user: "go ahead")

**Question.** Can the attention retrieval signature early in training predict which mechanism the hybrid ends up using?
- Earlier estimates are unusable as evidence:
  - §26 has n = 12 with off-diagonal data seeds.
  - The pooled AUC of 0.93 was withdrawn because it was confounded by bit-identical reruns.

**Runs.** Config A exactly (k8 GDN, conv-4 attention at layer 4, 5k steps), verified identical to `A_conv_k8.yaml` apart from snapshots.
- Snapshots at 500, 1000, 1500, 2000 and 3000.
- **20 fresh seeds, 100–119.** None has been used before under config A, so every run is a distinct trajectory (`configs/rec11_jobs.json`, group `rec_V3_ew`).
- Expected cost: about 5 h on one GPU.

**Outcome.** Recruited = the §21 probe (`probe_attention.py`, 256 prompts, N128) on `final.pt` shows an attention-zeroing drop ≥ 20 pp.

**Predictors** (`probe_snapshots.py` on each snapshot, N128, 256 prompts):
- `mass23`: max over heads of the attention mass at key+2/+3.
- `drop`: the ablation drop.
- Validation accuracy at N128 from `train_log.jsonl`.

**Tests (fixed now).**
- E1 (primary): `mass23` at step 2000 predicts recruitment. One-sided Mann–Whitney (recruited > not), α = 0.05; report AUC with a bootstrap 95% CI (2000 resamples, seed 0). Step 2000 is chosen from the §26 trajectory (AUC 0.82 there), *before* seeing any §32 data.
- E2 (secondary, Holm with E1): the same at step 1000.
- Descriptive, no tests:
  - AUC at every snapshot for `mass23`, `drop` and validation accuracy.
  - The earliest step at which a single threshold separates the two classes perfectly, if any.

**Gate.** If either class has fewer than 4 runs, E1 and E2 are reported as underpowered and not tested. The expected rate is about 40%, so this has a probability of about 2%.

**Reading.**
- E1 holds: the race is decided, and detectable, by about 40% of training. That gives a practical early-warning diagnostic and supports "the outcome is set early".
- E1 fails: the early signature does not predict the outcome, so the race is decided later or is not visible in this signature. The "decided early" description would then rest only on the freeze interventions.

**Result (2026-12-02 05:20 PST; `results/rec11_summary.md`).** **E1 NOT SUPPORTED; E2 NOT SUPPORTED.**
- Recruited 8/20 (seeds 106, 108, 111, 112, 114, 115, 117, 119). Both classes ≥ 4, so the tests are powered per the gate.
- E1: `mass23` at step 2000, AUC 0.64 [0.34, 0.88], one-sided p = 0.17, Holm 0.21.
- E2: step 1000, AUC 0.68 [0.40, 0.91], p = 0.10, Holm 0.21.
- **Validity problem found in the predictor.** `mass23` reaches only AUC 0.67 *at the final step*. 4 of the 8 recruited runs (106, 108, 114, 115) never show key+2/+3 mass.
  - Offset profile (`results/probe/offsets_V3_ew.txt`): each of these 4 runs has one head attending at **+1 (the value token)**, with mass 0.34–0.96.
  - Under conv-4, positions +1, +2 and +3 all have conv windows that contain both the key and the value. So these runs use the same fused-token mechanism at a different position.
  - **Correction to claim 3:** conv-4 heads attend at +1, +2 or +3, not only +2/+3. The earlier 10/10 heads at +2/+3 were a sample. The pre-registered conv-2 → +1 prediction is unaffected, since conv-2 allows only +1.

**Exploratory reanalysis (NOT pre-registered; chosen after seeing the failure).** I summed the mass over +1..+3 instead (`probe_snapshots.py --offsets 1 2 3`, giving `results/probe/rec11_snap_m123.csv` and `results/rec11_summary_m123_exploratory.md`).
- AUC at steps 500 / 1000 / 1500 / 2000 / 3000 / 5000: 0.59 / 0.65 / 0.76 / 0.77 / 0.96 / 1.00. The nominal p at 2000 is 0.024, but it is post hoc and is **not** evidence for E1.
- The structure is more informative than the AUC:
  - In all 12 non-recruited runs the mass stays at chance (0.01) at every step: no false alarms.
  - In recruited runs the signature *switches on* abruptly, at very different times. By step 1000, 1/8 have switched on; by 1500, 3/8; by 2000, 4/8; by 3000, 6/8; at 5000, 8/8 (seed 115 only weakly, at 0.33).
  - So the signature is a precise but late indicator. Half the recruited runs show nothing at step 2000.
- Reading, per the pre-registered "fails" branch: the outcome is **not visible by 40% of training** in half of the recruiting runs.
  - "The race is decided early" rests on the freeze interventions (§24, §25), not on observation.
  - An alternative description now fits the data as well: attention can switch on late, provided the recurrent path has not yet taken over retrieval. A test needs onset timing against GDN progress; not planned yet.

## 33. Does attention switch on only while the recurrent path is still weak? (pre-registered 2026-12-02 ~05:45 PST, before computing any §33 quantity; user: "yeah probe")

**Data.** No new training and no GPU. `results/probe/rec11_snap_m123.csv` (§32 runs, 20 seeds) already records, at each snapshot, the full accuracy `acc` and `drop`. So the **recurrent-path accuracy** is `acc − drop`: N128 accuracy with attention zeroed. I have looked at `mass` and the final outcomes, but not at this quantity.

**Test (fixed now).**
- F1 (primary): at step 1000 (before onset in 7/8 recruiting runs), recurrent-path accuracy is *lower* in runs that later recruit. One-sided Mann–Whitney, α = 0.05; report AUC.
- Descriptive:
  - The same at every step.
  - For each recruited run, the recurrent-path accuracy at its last snapshot before onset (mass +1..+3 < 0.1), compared with the non-recruited runs' median at the same step.
- Floor gate: if the median recurrent-path accuracy of the non-recruited runs at step 1000 is below 5%, N128 is too hard for a signal at that step. F1 is then reported as uninformative and not tested. The follow-up would be a GPU probe at N32 (about 10 min), pre-registered separately.

**Reading.**
- F1 holds: runs in which the recurrent path is slower to learn retrieval are the ones in which attention later switches on. That is observational support for the race, independent of the freeze interventions.
- F1 fails above the floor: the onset is not predicted by recurrent-path progress, which weakens the race description.

**Result (2026-12-02 ~05:50 PST; `results/rec12_summary.md`).** **F1 SUPPORTED, but narrowly.** The floor gate passed (non-recruited median at 1000 = 14.7%).
- F1: recurrent-path accuracy at step 1000 is lower in runs that later recruit. AUC 0.76, one-sided p = 0.029; medians 10.5% vs 14.7%.

| step | 500 | 1000 | 1500 | 2000 | 3000 | 5000 |
|---|---|---|---|---|---|---|
| AUC (lower in recruited) | 0.42 | 0.76 | 0.95 | 0.94 | 0.96 | 0.97 |
| median recruited / not | 4.7 / 4.2% | 10.5 / 14.7% | 15.0 / 28.4% | 16.7 / 38.8% | 3.4 / 54.1% | 2.1 / 69.5% |

- Pre-onset comparison: at its last pre-onset snapshot, 7/8 recruited runs sit below the non-recruited median at that step. The exception is seed 108 at step 500, where 5.2% vs 4.2% is essentially equal.
- Sensitivity checks (exploratory, done after F1):
  - Excluding seed 108, whose attention was already on at step 1000: AUC 0.73, p = 0.060. F1 is not robust to this exclusion.
  - Using only runs whose attention is still off: at step 1500, AUC 0.95, p = 0.001 (5 recruited); at step 2000, AUC 0.92, p = 0.007 (4 recruited). These are not contaminated by onset and are strong.
- Further observation: after onset, the recurrent path *loses* retrieval in recruited runs (median 16.7% at step 2000 → 2.1% at the end), while non-recruited runs keep improving (to 69.5%). Winner-take-all is actively consolidated, not just a matter of who learned first.
- Reading: observational support for the race, independent of the freeze interventions. Attention switches on in runs whose recurrent path is lagging, and the gap is clearest at 1500–2000 steps.
- Caveats:
  - Observational: a seed-level trait could slow the GDN and favour attention at the same time.
  - The primary test sits at p = 0.029 with one borderline sensitivity check; n = 20.

## 34. V8: which mechanism wins across in-context learning tasks? (pre-registered 2026-12-02 ~07:00 PST, before any §34 run; user: "go ahead with v8")

**Question.** Does the attention-vs-recurrence race depend on what the in-context task demands? This moves from exact lookup to rule inference.

**Tasks.** All three use MQAR's token grammar ("M key value ;" … "Q key -> answer ;"), with loss only on answers and a 64-way answer space (chance 1/64). Only what the context implies about the answer differs (`src/data/mqar.py`, `MQARConfig.variant`; unit tests in `tests/test_mqar_variants.py`).
1. **recall** (MQAR, existing): exact lookup of a key seen in context.
2. **class** (few-shot classification): the 512 keys fall into 64 fixed classes (key c_i belongs to class i mod 64), learnable in the weights.
   - The context shows one exemplar from each of n distinct classes, each bound to a random per-prompt label.
   - Each query is a *different* member of a shown class, and its answer is that class's label. The query key never appears in the context.
   - Loads n ∈ {4, 8, 16, 32, 64}.
3. **shift** (in-context function inference): keys c0..c63 stand for the integers in Z_64. Each prompt draws a rule y = x + b (mod 64) and shows n examples. Queries are integers *not* in the context.
   - Loads n ∈ {2, 4, 8, 16, 32}.

**Deviations from the agenda (V8).**
- Continuous in-context linear regression (Garg et al.) is replaced by the discrete `shift` rule. Real-valued inputs would need a different input pathway and loss, which would break comparability with the model and recipe.
- Chan et al.'s bursty-vs-non-bursty *training distribution* is not modelled. `class` keeps only the defining property: the query is a new exemplar of a class shown in context.

**Model and recipe.** Config A exactly (k8 GDN, conv-4 attention at layer 4, 5k steps); only the `data` block differs (`configs/rec/V8_{class,shift}.yaml`). The recall arm reuses the 30 existing config-A runs (§22-A seeds 10–19 and §32 seeds 100–119; 12/30 recruited).

**Stage 0: pilot (2 runs: seed 10 for class and for shift).**
- Gate: a task proceeds only if validation accuracy at its primary load at step 5000 is ≥ 0.50 (chance 0.016).
- A task that fails is reported, not run at scale, and redesigned separately.
- The pilot runs count as seed 10 of the main arms, since the config is identical.

**Stage 1 (only for tasks that pass the gate).** Seeds 11–19, giving 10 seeds per new task (≤ 18 runs).

**Measurements** (`probe_attention.py`, 256 prompts per load, seed 999):
- Full accuracy.
- Accuracy with attention zeroed.
- Accuracy with GDN layer 3 zeroed: the matched-depth control, now recorded for the recall arm too.

**Outcome.** Recruited = the attention-zeroing drop is ≥ 20 pp at the primary load: recall N128 (as before), class N64, shift N8.

**Tests (fixed now).**
- W1 (primary): recruitment falls in the order recall → class → shift (the agenda's prediction). One-sided Cochran–Armitage trend test, α = 0.05. If only recall plus one new task pass the gate, it becomes a one-sided Fisher test, recall > that task.
- Descriptive:
  - The rate per task, with a Wilson CI.
  - Bimodality: the fraction of drops that are ≤ 5 pp or ≥ 50 pp.
  - Median attention-zeroing and GDN-3-zeroing drops per task and load.

**Reading.**
- W1 holds: the race outcome depends on what the task demands. Attention wins most where exact lookup is needed.
- W1 fails with similar rates: the race reflects the architecture, not the task.
- W1 fails with the reverse order: attention matters more for inference than for lookup in this regime.

**Cost.** Pilot about 40 min; stage 1 ≤ 18 runs, about 5 h. One GPU, fully idle only (user rule 2026-12-02).

**Stage 0 (pilot) result (2026-12-02 10:31 PST; `logs/rec12_pilot.log`).**
- **shift: PASS.** Val acc at N8 is 0.886 at step 5000. The curve stays at chance until step 3000, then rises sharply (0.21 at 3500, 0.57 at 4000, 0.89 at 5000). Other loads: N2 0.65, N32 0.92.
- **class: FAIL.** Val acc at N64 is 0.099. The task is learned at small loads (N4 0.81, N8 0.61) but falls with load (N16 0.27, N32 0.15).
  - Per the gate, class is not run at scale. A redesign is not pre-registered here; candidates are a smaller primary load or longer training.
- Runs take about 5 min each, against about 35 min for recall, because the sequences are much shorter.
- Stage 1 for shift (seeds 11–19) launched. W1 falls back, as pre-registered, to a one-sided Fisher test of recall > shift.
- The class pilot is probed descriptively only and does not enter W1.

**Stage 1 result (2026-12-02 10:52 PST; `results/rec12_v8_summary.md`).** **W1 NOT SUPPORTED, and uninterpretable as designed.**
- Consistency check passed: the re-probe of the recall arm reproduces 12/30 recruited.
- W1 (fallback): recall 12/30 vs shift 1/10; one-sided Fisher p = 0.082.
- **Problem: most shift runs never learned the task.** Validation accuracy at N8 at step 5000, by seed:
  - Learned (3): seed 10 0.89, seed 12 1.00, seed 13 1.00.
  - Half-learned: seed 19 at 0.50, flat from step 2000.
  - Barely moving: seed 15 at 0.15.
  - At chance: seeds 11, 14, 16, 17, 18.
  - A recruitment rate over runs that never learned the task compares architectures that solved nothing, so W1 does not answer the V8 question.
  - The pilot gate (one seed) passed on a seed that happened to learn. Learnability itself is seed-dependent here. **Design lesson: gate on several seeds.**
- Descriptive, for the 3 learned runs (n = 3, no inference). The three seeds use three different paths:
  - seed 10: the attention drop is 20 pp at N8 (recruited), and the GDN-3 drop is 8 pp.
  - seed 13: attention 1 pp, but zeroing GDN layer 3 costs 68 pp. The recurrent layer next to attention carries the rule.
  - seed 12: neither drop exceeds 1.5 pp, so the rule is carried elsewhere (other GDN layers or MLPs).
- Status: V8 is paused before more compute. Two problems need fixing:
  - shift: train longer so that learning is not itself a lottery.
  - class: the pilot gate failed at N64.
  - Any new design will be pre-registered as §34b.

## 34b. V8 redesign: longer training and a multi-seed gate (pre-registered 2026-12-02 ~11:15 PST, before any §34b run; user: "yeah go for it", option b)

**Changes from §34.**
- 20k training steps instead of 5k (`configs/rec/V8b_{class,shift}.yaml`). Verified that only `train.steps` differs. The cosine schedule stretches to 20k.
- Primary load for class: N32 instead of N64, which looked too hard for this model size. Shift stays at N8.
- **Recall arm:** the §24 R control (config A at 10k steps, 16 seeds; 7/16 recruited in §24). It is re-probed for `acc_gdn3_off`, and must reproduce 7/16. The remaining mismatch, 10k vs 20k steps, is a stated caveat.

**Stage 0: pilot.** Seeds 10, 11, 12 for each task; 6 runs.
- Gate: a task proceeds only if **all 3** reach validation accuracy ≥ 0.50 at its primary load at step 20000.
- A failing task is reported and not run further in §34b.

**Stage 1.** Seeds 13–19 for each passing task, giving 10 per task (≤ 14 runs).

**Analysis set.** Runs that learned the task, meaning probe accuracy ≥ 0.50 at the primary load. Non-learners are excluded and reported. Recall runs are not filtered, as in §24.

**Outcome.** Recruited = attention-zeroing drop ≥ 20 pp at the primary load (recall N128, class N32, shift N8).

**Tests (fixed now).**
- W1b (primary): recruitment falls in the order recall → class → shift. One-sided Cochran–Armitage, α = 0.05. If one new task fails its gate: one-sided Fisher, recall > the remaining task.
- Descriptive:
  - The rate with a Wilson CI.
  - Bimodality.
  - Median attention and GDN-3 drops.
  - A per-run "carrier" label: attention (attention drop ≥ 20 pp), GDN-3 (GDN-3 drop ≥ 20 pp), both, or neither.

**Reading.** As in §34. The 3 learned 5k-step shift runs from §34 are descriptive only.

**Cost.** Pilot: 6 runs × about 20 min, 3 at a time, about 45 min. Stage 1: ≤ 14 runs, about 1.7 h. Re-probe of R (16 runs): a few minutes. One fully idle GPU.

**Result (pilot, 2026-12-02 ~12:05 PST).** Both tasks FAIL the gate. Under the pre-registration, stage 1 is not run, and W1b is not tested.
- Class, val acc at N32, step 20k: s10 0.18, s11 1.00, s12 0.32. s11 jumped from 0.18 to 1.00 between 4k and 6k. s12 was still rising slowly at 20k (0.07 → 0.32 from 12k on). s10 stayed flat around 0.17.
- Shift, val acc at N8, step 20k: s10 0.50, s11 0.18, s12 0.99. s10 sat on a 0.50 plateau from 6k onward (a partial solution). s12 jumped between 10k and 12k. s11 began rising only at 20k.
- Descriptive reading: learning either task is an abrupt event whose timing depends on the seed, spread from about 5k steps to more than 20k. Fixed-step training at this size gives a mix of learners and non-learners, so the learned-only subsets would be small and selected by seed.
- The 6 pilot checkpoints were not probed (not pre-registered). Further work on V8 waits for the user's decision.

## 35. V7: audit of public pretrained hybrids (pre-registered 2026-12-03, before any probe; user: "stop v8 ... and run v7")

**Question.** Do the small-model findings appear in real pretrained hybrids?
- Claim 1, dormancy: some attention layers are unused for retrieval.
- Claim 11, winner-take-all: retrieval is carried by one or a few attention layers, not spread across all of them.

**Prior work (stated up front).** Jet-Nemotron (PostNAS) and Bick et al. 2025 report that retrieval in hybrids concentrates in a few attention layers or heads. H1 and H2 are therefore expected. The contribution is a uniform test across six families with the same probe, plus the recurrent-layer readout below.

**Models.** Base checkpoints only (no instruct models). Natively supported in transformers 5.23, with no remote code.

| Model | Recurrent mixer | Attention layers | Arrangement |
|---|---|---|---|
| allenai/Olmo-Hybrid-7B | Gated DeltaNet | 8 of 32 | sequential |
| LiquidAI/LFM2-1.2B | short conv | 6 of 16 | sequential |
| Zyphra/Zamba2-1.2B | Mamba2 | 1 shared block, applied at 6 positions | sequential |
| ibm-granite/granite-4.0-h-1b-base | Mamba2 | 4 of 40 | sequential |
| nvidia/Nemotron-H-4B-Base-8K | Mamba2 | 4 of 52 blocks | sequential |
| tiiuae/Falcon-H1-1.5B-Base | Mamba2 | attention in all 24 layers | parallel (attention and Mamba side by side in each layer) |

Excluded:
- RecurrentGemma: gated licence.
- Jet-Nemotron and Hymba: need remote code.
- Qwen3-Next and Kimi-Linear: too large for one GPU.

**Task: in-context key–value retrieval in natural tokens.**
- Prompt: a header line, then N lines of `key: value`, then a blank line, then `key_q:`.
- Keys are distinct common lowercase words, a fixed list of 1000 built deterministically from the wikitext-2 training split: alphabetic, 4–9 letters, the most frequent first.
- Values are distinct random 4-digit numbers. The query key is drawn uniformly from the N keys.
- 200 prompts per N, seed 999. N ∈ {16, 64, 256}.
- Score: exact match under teacher forcing. The answer " dddd" is appended, and the prompt counts as correct only if the argmax at every answer token equals the target. This is equivalent to a greedy decode of the answer.

**Interventions** (forward hooks, no weight changes).
- Zero the output of one attention mixer before the residual add. For Zamba2's shared block, zero one application. For Falcon-H1, zero the attention branch of one layer.
- All attention zeroed at once.
- Each recurrent mixer zeroed individually, at the primary N only (descriptive).

**Damage control.** For every intervention, the mean NLL on 64 × 512-token windows of the wikitext-2 test split, as ΔNLL against the intact model.

**Primary N.** 64. If the intact model's accuracy at N64 is below 0.80, use the largest N in {16} with accuracy ≥ 0.80. If none qualifies, the model is excluded and reported.

**Definitions.** Δ_i = intact accuracy − ablated accuracy at the primary N, in pp, with a paired bootstrap 95% CI over prompts (2000 resamples).
- Critical: Δ_i ≥ 20 pp.
- Dormant for retrieval: Δ_i < 5 pp.

**Hypotheses.** Tested on the 5 sequential models. Falcon-H1 is analysed descriptively, because every layer has both attention and Mamba.
- **H1 (concentration):** critical attention layers are at most half of a model's attention layers. Supported if this holds in ≥ 4 of the 5 included models (≥ 3 of 4 if one is excluded).
- **H2 (dormancy):** at least one attention layer is dormant for retrieval. Same threshold as H1.
- **H0 (sanity, not a test of our claims):** zeroing all attention costs ≥ 20 pp. If it fails for some model, then retrieval runs through its recurrent layers. That would be reported as a finding (compare §34's GDN-3 carrier).

**Descriptive.**
- Δ profiles at each N.
- The share of the summed Δ carried by the top attention layer.
- ΔNLL for each intervention, flagging critical layers with ΔNLL ≥ 0.5 nats as "general damage" rather than retrieval-specific.
- The number of recurrent layers with Δ ≥ 20 pp.
- The Falcon-H1 per-layer profile.

**Not claimed.** These models differ in data, size and training recipe, so this cannot test the race mechanism. It only asks whether the end state (dormant attention layers, concentrated retrieval) is visible in practice.

**Compute.** Six models, one at a time, on one fully idle GPU, in bf16, with a memory cap. Mamba models use transformers' PyTorch path (no `mamba_ssm`). Estimated 2–4 GPU-hours in total. Downloads are about 35 GB.
