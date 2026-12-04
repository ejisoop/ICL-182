# Experiment Log

Chronological log of what was actually done. All times are server local (2026-11-18 onward).

## 2026-11-18 — Phase 1: environment
- The repository contained only `CLAUDE_CODE_PROMPT.md` and `RESEARCH_PROPOSAL.md`.
- Hardware: 7× L40S, shared with other users. GPUs 0–3 were busy with other users' jobs; GPUs 4–6 were idle at inspection.
- No torch was installed in the system Python. I created a uv venv `.venv` (Python 3.11) with torch 2.7.1+cu126, triton 3.3.1 and flash-linear-attention 0.6.0. The full lock file is in `requirements.lock.txt`.
- `fla.layers.GatedDeltaNet` forward and backward ran on an L40S in bf16. **No substitution of the Gated DeltaNet implementation was needed.**

## Phase 2–3: task, data, models
- Implemented the tokenizer, an independent text-parsing interpreter, the generator with template-hash splits, and the models: pure GDN and hybrids with attention at layer 2, 4 or 6.
- Parameter counts: pure 7,015,232; hybrids 6,944,504 (−1.0%).
- Generated `data/val.jsonl` (3000 prompts) and `data/test_cases.jsonl` (1000 paired cases). SHA-256 hashes are in `data/data_manifest.json`.
- Test suite: 38 tests pass. There were 2 initial failures, both bugs in the tests themselves:
  - One hand-written demonstration was ambiguous: `b=1, dax b 4` gives 4 under both `set` and `mul`.
  - One assertion was malformed.
  - Neither was a bug in the implementation.

## Phase 4: pilot
- At the time of launch, eric already had 2 GPU processes from a different project and session (ReCoLab), so the global cap was full.
- The pilot scheduler (`scripts/run_experiments.py --group pilot`) waits until the cap allows a launch.

### Pilot v1 (3 inits + 4 updates; seed 100; pure and hybrid_middle) — stopped at ~5k of 10k steps
- Throughput was about 0.12–0.16 s/step on an L40S (batch 128).
- Validation answer accuracy after 4k steps:
  - pure: ICL 20.5%, definition 22.2%
  - hybrid_middle: ICL 21.7%, definition 22.7%
  - Chance is 7.7% (1/13).
- Train loss on demonstration-result tokens fell to about 1.0–1.3, while answer loss stayed around 2.1–2.35.
- **Diagnosis:** the models learn single-operation demonstrations, but executing a 4-update program with variable cross-references is the bottleneck. This holds even in the definition condition, where no inference is needed. Both architectures would sit near a floor, and the comparison would be uninformative.
- **Protocol change, decided before any main run and recorded here:**
  - Query complexity becomes a config parameter (`data.n_init`, `data.n_stmts`).
  - The template now also encodes data flow: which variable slot each statement updates and reads. This keeps template-level held-out splits meaningful for short programs.
- **Calibration rule, stated before the calibration runs:**
  - Train **pure only**, seed 100, 6k steps, for 2 inits + 2 updates and for 2 inits + 3 updates.
  - Choose the *hardest* setting whose pure-model **definition-control** validation accuracy at 6k steps is ≥ 60%.
  - The calibration is blind to the hypothesis: it uses no hybrid and no ICL comparison. Pilots never run test evaluation (`--no-eval`).
- v1 pilot outputs are archived in `checkpoints/pilot_v1/` and `logs/pilot_v1/`.

### Calibration round 1 (pure, seed 100, 6k steps; validation set only)
| task (inits×updates) | val acc ICL | val acc definition |
|---|---|---|
| 2×2 | 38.9% | 47.1% |
| 2×3 | 36.6% | 36.1% |

- Neither setting reached the ≥60% threshold. Both were still improving when the cosine schedule ended.
- Diagnostic on the 2×2 model, validation set only: definition accuracy by operation is add 36%, mul 48%, set 48%, sub 56%. The model is undertrained on mod-13 arithmetic composition. There is no evidence of a pipeline bug.
- Infrastructure changes:
  - The lab GPU rule changed to *at most 2 distinct GPUs* (several processes on one GPU count once). The scheduler was rewritten to enforce this and to stack jobs per GPU.
  - Each seed's training stream is now cached to disk once and shared by the 4 architectures. The content is identical to on-the-fly generation (verified by test).
  - OpenBLAS and Inductor thread caps were added after thread-creation failures under heavy server load (load average 100–240).
- The Claude CLI crashed once mid-session. All processes and files survived, and work resumed.

### Calibration round 2 (pure, seed 100, **20k steps** = candidate main budget; validation set only)
- Grid: {2×2, 2×3} × lr {1e-3, 2e-3}.
- **Rule (stated before launch):** choose the hardest task whose pure definition-control validation accuracy at 20k steps is ≥ 70%, at its better learning rate. If none qualifies, choose the configuration with the highest definition accuracy.
- The hybrid is not involved, and test data is never touched.

**Round 2 results** (final step 20k; validation set: ~2.5k ICL / ~0.5k definition prompts)
| task | lr | val acc ICL | val acc definition |
|---|---|---|---|
| 2×2 | 1e-3 | 49.7% | 51.0% |
| 2×2 | 2e-3 | 50.3% | 53.7% |
| 2×3 | 1e-3 | 48.0% | **55.4%** |
| 2×3 | 2e-3 | 48.4% | 54.8% |

- No configuration reached 70%, so the fallback clause applies: **2×3 with lr 1e-3** has the highest definition accuracy.
- The four configurations are within about 4 points of each other. With roughly 500 definition validation prompts, that gap is within sampling noise (SE ≈ 2.2 pp), so the choice is effectively a tie-break. It is applied as pre-stated and not re-litigated.
- All curves were still rising at 20k steps, so models are **not converged** at the main budget. The main budget is kept at 20k steps (the budget the rule was stated for) because of compute and time limits on the shared server. This is recorded as a limitation: absolute accuracies are moderate (about 50% per prompt, so paired accuracy will be lower), and the architecture comparison is made at a fixed, non-asymptotic budget.
- **Final main config:** `n_init=2`, `n_stmts=3`, `lr=1e-3`, `steps=20000`, all else as in `configs/base.yaml`.
- Fixed val/test data are regenerated with this config: `data/val.jsonl` and `data/test_cases.jsonl` (1000 cases). The old v1 files are overwritten; v1 was never used for any reported result.

## Phase 5: main experiment
- 21:5x: fixed data regenerated (`data/data_manifest.json`; test sha256 `7f61fd65…`). Training cache pre-generated for seeds 0–4 (`data/train_cache/498feb34db_s*`).
- 22:01: scheduler launched with `scripts/run_experiments.py --config configs/base.yaml --group main --jobs-per-gpu 4`. eric was using 0 GPUs at launch; jobs are placed on GPUs 4 and 5, for at most 2 distinct GPUs.
  - Throughput is about 0.6 s/step with 4 jobs per GPU.
  - The seed-1 jobs started before the seed-1 cache was written, so they generate data on the fly. The content is identical (tested); it only costs more CPU.
- Before any main result existed, the analysis and figure scripts were dry-run on *synthetic* raw files, written to the scratchpad and not to `results/`. Two cosmetic figure fixes followed (legend placement, log-axis tick labels). No analysis code was changed.
- 04:42 (11-19): all 20 main runs finished (rc=0) and were evaluated on the fixed test set. Results are in `results/raw/`.
- 04:50: the pre-registered analysis was run (`scripts/analyze_results.py`). **No hybrid-vs-pure difference** on any endpoint: all Holm p = 1 and all seed-paired p > 0.14. Placement ANOVA p = 0.96. No H3 interaction.
- **Unexpected observations, reported as observed:**
  1. **Bimodal outcome determined by seed, not architecture.** Seeds 1 and 4 "take off" (paired accuracy 68–90%) in **all four** architectures. Seeds 0, 2 and 3 plateau at about 21–26% in all four. This drives the very wide seed CIs.
  2. **ICL equals the definition control from k = 1 onward.** Paired accuracy is flat in k = 1…8 and equal to definition paired accuracy, within about 1 pp, in every run. A single individually unambiguous demonstration suffices to identify the operation, so the task as calibrated does not stress rule inference. The bottleneck is program execution.

### Exploratory follow-up (post hoc; NOT pre-registered): data stream vs initialisation
- **Question:** is the seed effect in (1) caused by the training-data stream or by the initialisation? Seed fixes both in the main design.
- **Design:** pure only, 20k steps, validation only (`--no-eval`-style, test set untouched). Data-stream seed ∈ {0 (failed in all main runs), 1 (succeeded in all)} × init seed ∈ {10, 11, 12}, giving 6 runs. Jobs are listed in `configs/seedsplit_jobs.json`.
- **Reading, stated before the runs:**
  - If take-off (final validation definition accuracy > 70%) tracks the data seed, the main comparison is effectively governed by a data-order lottery.
  - If it varies across init seeds within a data stream, initialisation matters.
- **Code change:** `train.py` gained `--data-seed` (default = `--seed`, so main runs are unaffected). `run_experiments.py` names such runs `<arch>_s<seed>_d<data_seed>`.
- 06:39: follow-up finished (6/6, rc=0). Final validation definition accuracy:

  | init | data stream 0 | data stream 1 |
  |---|---|---|
  | 10 | 50% | 49% |
  | 11 | 50% | 87% |
  | 12 | 83% | 53% |

  **Take-off does not track the data stream.**
- Check: all 4 architectures were built with the same seed and compared. 99.8% of initial parameters differ. Shared within a seed are only the data, the norm constants, and GDN layers 0–1 `A_log`, `dt_bias` and short-conv weights. The candidate cause (untested) is the initialisation of the early-layer decay and convolution parameters.
- Added figures 8 (per-seed curves) and 9 (follow-up). Report §10 filled in.

## Phase 6: final verification
- Test suite after all code changes: 33 passed on CPU (10 CUDA-skipped). The 11 CUDA model tests passed on GPU 4. Total: 44/44.
- `scripts/run_experiments.py --group main` reports 0 pending jobs (idempotent).
- Re-running `scripts/analyze_results.py` from `results/raw/` reproduces `results/stats.json` and `h1_comparisons.csv` byte-for-byte (md5 check).
- `scripts/generate_figures.py` regenerates all 9 figures (PNG + PDF), and each was inspected visually.

## Phase 7: continued work (user asked to keep going), 11-19
### Exploratory experiment A: does early GDN initialisation decide take-off? (post hoc; design fixed before runs)
- **Setup:** pure model, data stream 1 throughout (same as the §10 follow-up).
- **Code:** `--early-init-seed S` transplants `blocks.{0,1}.mixer.inner.{A_log, dt_bias, q/k/v_conv1d.weight}` from seed S's initialisation. Everything else is the `--seed` initialisation. Verified by `test_early_init_transplant`.
- **Known from the follow-up (data 1):** init 11 takes off; inits 10 and 12 plateau.
- **Runs** (`configs/earlyinit_jobs.json`):
  - body 10 + early 11
  - body 12 + early 11
  - body 11 + early 10
  - body 11 + early 12
  - reruns of (11, 11) and (10, 10), to measure run-to-run non-determinism of the fla kernels
- **Prediction if early-layer init is decisive:** both early-11 transplants take off (final validation definition accuracy > 70%), and both body-11 runs with early 10 or 12 plateau.
  - If instead take-off follows the body, the hypothesis is rejected.
  - If the reruns disagree with their originals, take-off is partly stochastic beyond the seed.
- **Result (15:23; final validation accuracy on definition prompts, ICL in brackets):**

  | body seed | early seed | definition | ICL | take-off? |
  |---|---|---|---|---|
  | 10 | 11 | 89.4 | 82.0 | yes |
  | 12 | 11 | 47.9 | 46.3 | no |
  | 11 | 10 | 80.1 | 72.2 | yes |
  | 11 | 12 | 96.8 | 89.9 | yes |
  | 11 | 11 (rerun) | 87.1 | 79.3 | yes (original 87.1 / 79.3, identical to 3 digits) |
  | 10 | 10 (rerun) | 50.1 | 45.4 | no (original 48.8 / 45.6) |

- **Verdict: the prediction is not met; the early-layer hypothesis is rejected as a sufficient explanation.** Both body-11 runs took off despite foreign early tensors (prediction: plateau). Only one of the two early-11 transplants took off.
  - Take-off is not decided by the early tensors alone, and not purely by the body either: replacing the 6 small early tensors flipped body 10 from plateau to take-off.
  - Reruns reproduce their originals closely, so outcomes are essentially deterministic given the init and data; the fla kernels' non-determinism is too small to flip them.
  - Reading: take-off is a sensitive function of the whole initialisation (small perturbations can flip it, but not always). Why the 4 architectures agreed within each main seed remains unexplained.

### Experiment 2 (ambiguous demonstrations): launch
- Pre-registered in `IMPLEMENTATION_PLAN.md` §9 before any run.
- Fixed data in `data/amb/` (test sha256 `60253b96…`). Training cache in `data/train_cache/2a07df57a2_s*`.
- New generator tests: each ambiguous demonstration is consistent with exactly 2 operations, with confusers uniform. Pairs stay valid. Identifiability by k matches 1 − 3^(1−k). The original task is unchanged byte-for-byte (manifest hashes reproduced).
- 12:40: the scheduler was launched alongside experiment A.
  - **Scheduler bug found and fixed:** the per-GPU stacking limit used `max(own jobs, user processes)`, which undercounted. One job (`amb/hybrid_early_s0`, <2 min old) landed as the 5th process on GPU 4.
  - That job and the scheduler were stopped. The scheduler now counts the user's visible GPU processes plus its own jobs that have not yet initialised CUDA.
  - The distinct-GPU cap (2) was never exceeded.
- 12:45: the scheduler was restarted. It skips the two already-running seed-0 jobs and resumes the rest.

### Experiment 2: freeze, resume bug, relaunch (11-19 / 11-20)
- **Freeze:** at 2026-11-19 16:38:50–16:39:09 all 8 running experiment-2 jobs and their scheduler stopped writing at the same moment (steps ~7.9k–9.4k).
  - No traceback, no out-of-memory error, disk fine. Most likely the whole process group was suspended along with the CLI session that launched it (not verifiable after the fact).
  - The processes held GPUs 4/5 without progress until they were terminated at 2026-11-20 11:15 (~18.5 h lost).
  - The completion waiter only counted result files, so it did not detect the stall.
- **Resume bug:** resuming from `latest.pt` crashed (`TypeError: RNG state must be a torch.ByteTensor`). `load_checkpoint` used `map_location="cuda"`, which moved the saved RNG states onto the GPU. Fixed by restoring them as CPU tensors; regression test `tests/test_checkpoint.py`.
  - The main experiment never resumed a run, so it is unaffected.
- **Relaunch (11:20):** the scheduler is now started with `setsid` (detached from the session), with jobs-per-gpu 5. Interrupted runs resume from step 8000, and the waiter now also stops on 30 min without file activity.
  - Resumed runs have duplicate train-log entries for steps 8000–~9350; readers keep the latest entry per step.
  - Training data and model state resume exactly from the step-8000 checkpoint, so outcomes are unaffected apart from kernel non-determinism.
- 2026-11-20 18:18: all 20 experiment-2 runs finished (rc=0) and were evaluated.

### Experiment 2: results (analysis exactly as pre-registered in §9; `scripts/analyze_exp2.py`)
- Primary (seed-paired t, Holm over 3): early −9.4 pp (p = 1.0), middle +8.0 (p = 1.0), late +9.6 (p = 1.0). Small-k also null. H2: Friedman p = 0.25. H3: interactions −1.4…+2.5 pp, Holm p = 1.0. **H1–H3 not supported.**
- Take-offs (definition individual accuracy > 70%): pure s4; middle s0, s1; late s1, s4; early none. All-4 agreement in 2/5 seeds, matching independence at the 25% rate (expected 1.6). The Experiment-1 within-seed sharing did not replicate.
- Inference is exercised: accuracy rises from k = 1 to k ≈ 4. ICL is 6–10 pp below definition on the primary endpoint.
- Exploratory (post hoc; added to `analyze_exp2.py` → `exp2_runs.md`): take-off runs are near-ideal Bayesian combiners. Identifiable-prompt accuracy 86.1% vs definition 86.8%. At k = 1, accuracy is 1.01–1.19 × half the definition accuracy. The pure GDN run (s4) is as good as the hybrids.
- Fig 8's title said "success is shared across architectures within a seed", which is false for Experiment 2; changed to a neutral title for both experiments.

## Phase 8: load-scaling pilot (user approved 2026-11-20)
- **Motivation** (report §12): in Experiments 1–2, program execution (the take-off lottery), not inference, decided outcomes, and 3 commands never stressed a recurrent state. The user asked whether the direction is "cooked". I proposed one pilot that stresses binding capacity with trivial execution, and the user approved it.
- **Built before any pilot run:**
  - `src/data/recall.py`: new task and its own vocabulary, with 512 made-up command tokens and an independent solver;
  - `configs/recall.yaml`;
  - `scripts/generate_recall_data.py`: fixed `data/recall/` sets; val sha256 `14d89286…`, test `fe75dce5…`;
  - `scripts/evaluate_recall.py`: scores every query;
  - `scripts/analyze_recall.py`: dry-run on synthetic data in the scratchpad recovered the injected effects;
  - tests `tests/test_recall.py` (9 pass);
  - `data.task: recall` switch in `train.py`; the scheduler picks the evaluator by task.
- Smoke test (speed only, seed 99, scratchpad, not analysed): the first attempt was killed by a CLI crash after 100 steps (both processes SIGKILLed together; not OOM). It was relaunched detached.
  - The first 100 steps took ~2.7 s/step, which includes Triton autotuning per new sequence length. The steady-state speed decides the step budget (below).
- Steady state measured: ~0.49 s/step (pure) and 0.53 s/step (hybrid_middle) with 2 jobs on one GPU. Budget kept at 20k steps.
- 00:05: pilot pre-registered in `IMPLEMENTATION_PLAN.md` §11, including the decision rules for "cooked" vs alive. Launched 4 archs × seeds 0, 1 with the GPU-cap scheduler (detached with `setsid`).
- Note: a GPU idle reaper (`~/.local/bin/gpu-idle-reaper`) started at 2026-11-21 00:00, after all earlier incidents. It kills eric's GPU processes that sit at 0% for 15 min. Jobs here compute continuously and checkpoint every 2000 steps.

### Phase 8 incident: user-slice resource exhaustion (2026-11-21 → 11-23)
- **What happened:** all of eric's processes (every session, tmux, cron) share one cgroup, `user-1013.slice`: 6-CPU quota, memory throttle at 175G (hard max 200G), 4096 tasks.
  - On 11-20, 11-21 and 11-22, several sessions ran detached jobs at the same time: this project's 8 training runs with 4 data-loader workers each, and another project's 32-worker data collection.
  - Together they pushed the slice into its memory throttle. Every process stalled: Claude CLI, GPU jobs, `nvidia-smi`, and new logins. On 11-22 the user was locked out.
  - In hindsight this also explains the Experiment-2 freeze (11-19 16:39) and the "Terminated" pilot launch (11-21 00:11). My earlier "suspended with the session" explanation was wrong.
- **My share:** 8 concurrent jobs × (main process + 4 loader workers that copy the parent) with OMP 4. That was sized from `nproc`=128, not from the 6-CPU quota, and the jobs were never measured before fan-out.
- **Fixes (following the new rules in ~/.claude/CLAUDE.md):**
  - recall config `num_workers: 0`: data generation is 6 ms/batch, so each job is one process. `train.py` uses `OMP_NUM_THREADS` (default 1) threads; the DataLoader supports 0 workers.
  - Sized one job before fan-out (`/usr/bin/time -v`, hybrid_middle, 400 steps, alone on GPU 2): peak RSS 1.66 GB, 5 threads, ~0.8 CPU, ~0.17 s/step (so ~1 h per 20k-step run).
  - `scripts/run_experiments.py`:
    - `--max-jobs` (default 2) concurrent jobs;
    - `eric-headroom` must pass before every launch;
    - every job runs under `systemd-run --user --scope -p MemoryMax=4G -p TasksMax=128`, with all BLAS/OMP threads = 1;
    - load shedding: if headroom fails while jobs run, stop the newest job (it resumes from its checkpoint) and re-queue it at most 3 times.
  - Pilot concurrency: 2 jobs (one per GPU), ~1.6 CPUs, because the other project was using ~3.7 of the 6 CPUs at launch time.
- The aborted 11-21 pilot directories (no checkpoints, no evaluations) were moved to `checkpoints/_aborted/recall_killed_20261121`.

### 2026-11-23 18:29 PST - Mod-13 pilot failed the learnability check

- `pure_s0` and `hybrid_early_s0` stayed near `ln(13) = 2.5649` in training answer loss from about step 1,000 through the last logged step, 12,400.
  At step 12,400, both answer losses rounded to 2.5649 and the gradient norms were 0.136 and 0.142, respectively.
  Across the 12 logged validation evaluations, ICL accuracy averaged 6.61% for both runs and definition accuracy averaged 7.22% for pure and 7.11% for early, near the 7.69% chance rate.
- Both runs are classified as failed under §11 rule 1.
  The chance-level validation traces and flat training loss are the basis for the abort, without a terminal test-set score.
  With independent uniform `x` and `c`, `a = (x + c) mod 13` is independent of either operand by itself.
  Retrieval alone and arithmetic without retrieval each have zero expected loss advantage, even when the binding is explicitly defined.
  This modular sparse-parity structure offers no reward for learning either subskill in isolation, so the runs give no capacity readout.
- No recall job was running on the local machine.
  Moved the two local run directories to `checkpoints/_aborted/recall_mod13_20261123/`.
  The `iconlab` host was not reachable by its recorded hostname from the local machine, so its job state and archive copy are pending access.
  Experiment 1 and 2 artifacts were preserved.

## Phase 9 - MQAR implementation and verification (2026-11-23 18:44 PST)

- Added direct key-value retrieval with 512 keys, 64 independently sampled values and query-only supervision.
  The user chose four distinct queries at `N = 4` and eight at each higher load.
  Fixed split files and hashes are recorded in `data/mqar/data_manifest.json`.
  The mod-13 generator, configs and fixed data remain reproducible.
- Added the eight-attention-layer transformer and the 32-dim GDN query/key option with the 64-dim value heads and `d_model = 256` held fixed.
  Actual parameter counts with the MQAR vocabulary are below.

| Architecture | GDN key dim 64 | GDN key dim 32 | Change at 32 |
|---|---:|---:|---:|
| Transformer | 6,733,056 | | |
| Pure GDN | 7,298,880 | 6,766,400 | -532,480 |
| Early hybrid | 7,228,152 | | |
| Middle hybrid | 7,228,152 | 6,762,232 | -465,920 |
| Late hybrid | 7,228,152 | | |

- The full suite passed on the Mac CPU (61 passed, 14 CUDA skips) and with CUDA enabled on an authorized Thunder Compute L40 (76 passed).
  CUDA used the pinned Torch 2.7.1+cu126, Triton 3.3.1 and FLA 0.6.0 versions from the earlier runs.
  The Thunder CLI required an update from 2.0.71 to 2.3.0 before provisioning.
  No experiment training was launched before verification.

## Phase 10 - MQAR sizing and learnability gates (2026-11-23 PST)

- 18:46: Committed the §12 pre-registration (`8aca206`) before launching the sizing job.
  The dedicated Thunder host had one NVIDIA L40 and six vCPUs.
  GNU time and a dedicated headroom check were installed, and user scopes were verified to enforce 4 GiB of memory and 128 tasks.
  The MQAR test file was withheld from the host for sizing and both validation gates.
- 18:50: The single 400-step `hybrid_middle` sizing run (seed 99) completed with exit code 0.
  GNU `/usr/bin/time -v` measured 1,640,728 KiB peak RSS (1.56 GiB), 115% average CPU and 223.97 seconds wall time including first-use kernel compilation, evaluation and checkpointing.
  Steps 51–400 averaged 0.196 seconds per step.
  Peak sampled main-process threads were 49 and peak sampled GPU memory was 11,753 MiB of 46,068 MiB.
  The 4 GiB and 128-task caps leave headroom, so no cap change was needed.
  No test data was used.
- 18:51–18:52: Started the original transformer gate and stopped it at the user's request after the time estimate for the full pilot.
  The last logged row was step 100, before the first validation evaluation or checkpoint.
  No §12 gate or pilot decision was reached, and no original pilot arm was launched.
- 18:53: The user chose a smaller validation-only comparison with an elapsed-time budget of 30 minutes.
  This supersedes the requested §12 training plan for this session.

## Phase 11 - Compact MQAR validation study (2026-11-23 PST)

- 18:54: Committed the compact design and decision rules in §13 (`9d47dc8`) before launching training.
- 18:55: Started the compact study on the same L40 with a systemd deadline of 19:23:28 PST.
  The fixed test file remained off the host.
- 18:58: The 400-step compact sizing run finished with exit code 0.
  GNU time measured 1,581,348 KiB peak RSS (1.51 GiB), 134% CPU and 151.04 seconds wall time including cold compilation, evaluation and checkpointing.
  Steady-state training took about 0.058 seconds per step, with 49 peak sampled main-process threads and 4,185 MiB peak sampled GPU memory.
  All runs used the same 4 GiB and 128-task scope limits and mandatory headroom checks.
- 18:58–18:59: The compact transformer (1,006,208 parameters, seed 0) finished all 1,500 steps.
  At step 1,000 its training answer loss was 3.2701, so the chance-loss abort did not fire.
  Step-1,500 validation accuracy was 11.25% at `N = 16` versus the 90% requirement, and training answer loss was 3.1847.
  The §13 transformer gate failed, and the controller stopped with its planned gate-failure exit code before running either seed-0 GDN arm.
  Sizing plus the gate took 4 minutes 7 seconds on the host.
- The compact hybrid sizing trace had 97.75% validation accuracy at `N = 16` after 400 steps with seed 99.
  This is a pipeline sanity check from the sizing run.
  It does not establish a capacity or architecture difference.
- Verified the fixed validation file and the downloaded model weights, metadata and logs against their remote SHA-256 values.
  The fixed test file was never transferred or evaluated.
  `scripts/analyze_mqar.py` was checked against synthetic per-query CSVs for the full pilot and produced the compact curve from the actual validation logs.
- 19:01: Deleted the dedicated L40 instance after verifying the local copies, with the user's approval.

## Phase 12 - §12 MQAR pilot on the lab server (2026-11-24)

- The user asked to stop all other work (the two-clue replication on `main`) and run this branch's experiment. Running the unexecuted §12 pre-registration as written: transformer gate, then pure gate, then the 14-run pilot.
- Set up as a git worktree (`../icl2-mqar`) so the uncommitted two-clue work on `main` is untouched. The `.venv` is shared by symlink.
  - Full test suite on CPU: 61 passed, 14 CUDA skips.
  - Data hashes match `data/mqar/data_manifest.json`.
- Moved the Thunder gate directory (stopped at step 100, no checkpoint) to `checkpoints/_aborted/mqar_gate_thunder_stopped_20261123/`, so the gate starts from a fresh directory.
- Lab-server rules apply: at most 1 GPU (the user's current limit), 4 G/128-task scopes, headroom checks, `num_workers = 0`, one BLAS thread.
- First gate launch went to GPU 2, which the user had asked to keep free.
  - Stopped it after ~600 steps (archived in `_aborted/mqar_gate_gpu2_restart_20261124`). Measured on this server: 1.5 GB RSS, 0.15 s/step, answer loss 3.45 at step 600, already below ln 64 = 4.16.
  - Added `--gpus` (allowlist) to `run_experiments.py`.
- The user then approved GPU 2, but another user took it before relaunch, and no GPU was idle. The scheduler now waits with `--max-gpus 1` and takes the first idle GPU (it does not stack on other users' GPUs; the job needs ~12 GB).
- 16:21–16:34: the third gate launch ran to completion on GPU 2 (rc = 0, 744 s, 0.15 s/step). The two earlier launches (15:08, 15:13) were shed by the scheduler when `eric-headroom` failed ~30 s after launch; the cause was not captured. The train log contains duplicate early rows from those starts.
- **§12 transformer gate: FAILED.** Step-5,000 validation accuracy at N = 16 was 13.9% (requirement ≥ 90%).
  - Trajectory (validation %, N = 4/8/16/32/256): step 1k 27/14/8/5/2 → 3k 49/29/9/5/3 → 5k 51/35/14/9/2.
  - Training answer loss 3.37 → 2.97, so not stuck at chance (ln 64 = 4.16), and the chance abort did not fire. Still only 51% even at N = 4.
- Per §12.2, stopped before running anything else. GPU released.
- Existing evidence for diagnosis: the 400-step `hybrid_middle` sizing run (same 8-layer, d = 256 setup, seed 99) reached 99.5% at N = 16, 95% at N = 32, 78% at N = 64 and 48% at N = 128. The task, masking and pipeline therefore work. The failure is specific to the all-attention control under this optimiser and schedule (lr 1e-3, 1k warmup). It matches the compact §13 transformer failure (11% at N = 16).

**2026-11-24 19:14 → 2026-11-25 02:50 — LR diagnostic (§14) lost to a silent CPU fallback.** Both runs (lr 3e-4, then 1e-4) launched on GPU 6 at 19:14/19:14:51 and were OOM-killed by their 4G scope cap ~12 s later (rc=137). Their logs show `Triton is not supported on current platform, roll back to CPU` and `no accelerator is found`: CUDA was not visible to the process at that moment, `train.py` silently fell back to CPU and exceeded the cap. A CUDA check at 02:50 on GPUs 5 and 6 succeeded, so the cause was transient. The two 30 s "sheds" of the gate at 15:09/15:14 were probably the same failure. My completion monitor's `pgrep -f` pattern matched its own command line, so it never reported the scheduler exit; ~7.5 h idle. Fixes: `train.py` now raises if CUDA is requested but unavailable; dead run dirs removed (no steps were trained); scheduler relaunched 02:5x, waiting for an idle GPU (all 7 occupied by other users at relaunch); watcher keyed on the scheduler PID.

**2026-11-25 03:54–04:26 — §14 LR diagnostic: both FAIL.** Transformer seed 0, 5k steps, GPU 3. Validation accuracy at step 5000 (N4/N8/N16/N32/N64/N128/N256, %): lr 3e-4: 51.8/33.6/12.8/8.9/5.2/4.1/2.1; lr 1e-4: 53.0/35.6/13.9/8.7/5.9/4.5/2.4 (gate: N16 >= 90%). Both are essentially identical to the lr 1e-3 gate run (51/35.3/13.9/...), and all three trajectories plateau at ~50% N4 / ~35% N8 from step ~3k. A tenfold LR range does not move the plateau, so the transformer failure is not an LR problem. Per §14 ("if neither passes: report and stop unless the user decides otherwise") the pilot is not launched. GPU released (no eric GPU jobs running). Attention code (`src/models/common.py`: RoPE, SDPA is_causal) looks standard on a first read; root cause not yet diagnosed.

**2026-11-25 ~04:45 — §15: user chose to drop the transformer control and proceed.** Logged as deviation §15 in IMPLEMENTATION_PLAN. `scripts/mqar_chain.sh` runs the pure gate (`configs/mqar_pure_gate_jobs.json`) and, only if it passes (val N8 ≥ 90% at step 5000), the 12-run pilot (`configs/mqar_pilot_jobs.json`; pure & hybrid_middle in both arms first, then early/late). One GPU, two jobs at a time. Scope cap raised from 4G to 6G (operational: GDN/Triton compile headroom; the cap only limits runaway jobs). Log: `logs/chain_mqar_pilot.log`.

**2026-11-25 04:28–04:48 — pure gate PASS.** pure, head width 64, seed 0, GPU 5. Validation at step 5000: N4–N128 100.0%, N256 98.25% (gate: N8 ≥ 90%). Pure GDN (64-dim heads) is already near ceiling at the highest tested load after 5k steps, so R3 (load too low → Arm B primary) is likely in the pilot. Pilot launched 04:48 on GPU 5 (pilot64 pure s0 + hybrid_middle s0 first).

**2026-11-25 04:50–04:56 — GPU mapping bug found and fixed; transformer diagnosis started (plan §16).**
- **Bug:** the scheduler set `CUDA_VISIBLE_DEVICES=<nvidia-smi index>` without `CUDA_DEVICE_ORDER=PCI_BUS_ID`. CUDA's default (FASTEST_FIRST) enumeration need not match nvidia-smi's, so jobs could land on a different physical GPU than logged. Observed: pilot64 `hybrid_middle_s0` logged "GPU 5" but ran on physical GPU 6 (another user's, 43.8/46 GB used) while `pure_s0` correctly ran on GPU 5, so eric briefly used 2 GPUs against the user's one-GPU instruction. Likely also the cause of the 19:14 CPU-fallback failure (job mapped to a full/unavailable device). Earlier runs' logged GPU indices (all experiments on both branches) are therefore not reliable records of the physical GPU.
- **Fix:** `CUDA_DEVICE_ORDER="PCI_BUS_ID"` added to the job env in `scripts/run_experiments.py` (this branch and main); verified index→UUID mapping for GPUs 5 and 6. Chain/scheduler stopped (PIDs 211965, 1850809), misplaced hybrid_middle_s0 killed (PID 1904569, ~step 1000, no checkpoint used) and archived to `checkpoints/_aborted/pilot64_hybrid_middle_s0_wronggpu_20261125`; pilot scheduler restarted 04:53 with `--gpus 5`; hybrid_middle_s0 restarted from scratch on physical GPU 5 (verified by UUID). pure_s0 continued undisturbed (its eval runs in its own shell).
- **Transformer diagnosis §16:** D2 (N=4 only) running on GPU 5 since 04:55. D1 (attention + short conv) OOM'd at first launch on the crowded GPU (no steps); rerun queued after D2.

**2026-11-25 05:00–05:15 — transformer diagnosis (§16) result.** `scripts/diag_transformer.py`, N=4 only, batch 64, lr 1e-3, GPU 5 (raw output `logs/diag_transformer_ablations.txt`).
- D2 (full training code, N=4 only, 2k steps): val N4 51%. An 8-layer transformer cannot solve 4 key-value pairs, so the failure is not about long contexts.
- Ablations at 1.5k steps, val N4: base 48%, fp32 49%, no RoPE 52%, hand-written attention 49%, 2 layers 53%; pure GDN 99.2%. Not precision, RoPE, the SDPA kernel or depth.
- Per-query accuracy (queries 1–4 of a prompt that queries all 4 keys): base [26, 34, 48, 86]% at 1.5k and [26, 36, 51, 98]% at 6k steps = 1/4, 1/3, 1/2, 1: the transformer answers by **elimination** (pick a bound value not yet given as an answer) and never learns key matching. The same strategy predicts the gate's N8 35% (H8/8 = 34%). Base run to 6k steps does not escape this plateau.
- **Attention + GDN-style short causal conv (size 4) on q/k/v: 99.6% at 500 steps, 100% at 1.5k**, all query positions. The missing piece is the previous-token step of the induction circuit, which the conv supplies (GDN layers have the same conv).
- Conclusion: no coding bug; the plain transformer gets stuck in an elimination shortcut under this recipe. A transformer with short conv is a working attention control. Using it in the pilot is a design change awaiting the user's decision. The full-mix conv gate needs ~21 GB of GPU memory, which does not fit beside the two pilot jobs on GPU 5 right now.

**2026-11-25 05:14 — §17 conv-transformer control set up.** User chose "add conv-transformer". Pilot scheduler (PID 2317486) stopped; running jobs (pilot64 pure_s0, hybrid_middle_s0) continue. `scripts/mqar_chain2.sh` (PID 4092251) waits for the next free slot on GPU 5 for the conv-transformer gate, then resumes the pilot with `configs/mqar_pilot_jobs_tconv.json` (pilot + transformer s0/s1 conv) if it passes, else `configs/mqar_pilot_jobs.json`. pure_s0's test eval is run by a separate watcher with CUDA_DEVICE_ORDER=PCI_BUS_ID once its training ends.

**2026-11-25 05:25–05:35 — pivot to §18 (user: "yeah pivot so ur rec").** Stopped chain2 (4092251) and its scheduler (4092254), killed pilot64 pure_s0 (1851052, ~4.5k/20k steps) and hybrid_middle_s0 (2322748, ~3k/20k) without test evaluation; partial checkpoints left in place, unused. Verified fla GDN forward/backward at key head widths 32/16/8. §18 pre-registered (width rule and step-2 decision rules fixed before any run). `scripts/mqar_sweep_chain.sh` launched 05:34 (log `logs/sweep_chain.log`): conv-transformer gate (24 GB) and sweep k16 on physical GPU 5 (verified by UUID); k8 and k32 queued; step 2 launches automatically from the width rule.

**2026-11-25 05:34–07:07 — §18 step 1 results (validation, step 5000, %; N4/8/16/32/64/128/256).**
- conv-transformer gate (§17): 100/100/100/100/100/100/100 → **PASS** (99.4% at N16 already at step 1000). The positive control works.
- pure k32: 100/100/100/100/100/99.2/93.8 → not eligible (N256 ≥ 90% of N8).
- pure k16: 100/100/100/100/99.1/93.8/76.4 → eligible. Still rising at 5k (N256: 42→58→68→76 at 2k–5k), so part of its deficit may be training time, not capacity.
- pure k8: 100/100/98.5/95.8/78.0/48.2/21.8 → eligible; flat from 4k (a capacity ceiling).
- Width rule → **k16** (largest eligible). Step 2 (pure vs hybrid_middle, seeds 0–2, k16, test eval) launched 07:07 on GPU 5. Note for interpretation: at k16, pure's validation headroom is ~6 pp at N128 and ~24 pp at N256, so the 10-pp threshold is practically reachable only at N256.

**2026-11-25 07:07–08:40 — §18 step 2 result: INCONCLUSIVE (pre-registered rule).** pure vs hybrid_middle, GDN key width 16, seeds 0–2, 5k steps, fixed test set (`results/mqar_cmp_k16/summary.md`, `load_curves.png`, raw CSVs in `results/raw_mqar_cmp_k16/`). All 6 runs pass R1 (100% at N8). Test accuracy at N256: pure 64.8 / 75.8 / 52.6, hybrid 69.8 / 55.8 / 72.7 (seeds 0/1/2). hybrid − pure at N128: +1.8 / −10.7 / +12.7 pp; at N256: +5.0 / −20.1 / +20.1 pp (mean +1.7). Threshold met only in seed 2, and seed 1 shows the opposite sign of the same size. Descriptively: no consistent hybrid advantage; the difference between seeds (≈ ±20 pp at N256, within each architecture) is far larger than any architecture effect. Pre-registered consequence: propose more seeds; nothing further launched. GPU released.

**2026-11-25 ~08:58 — §19 confirmatory run queued.** User: deadline no longer binding; up to 2 GPUs allowed. §19 pre-registered (width 8, 8 seeds, 10k steps, N128 primary with t-CI + sign-flip). Scheduler: `configs/mqar_conf_jobs.json`, `--max-gpus 2 --jobs-per-gpu 3 --max-jobs 6`, log `logs/sched_mqar_conf.log`. At launch no GPU was idle, so the scheduler waits.

### 2026-11-25 20:55 — §19 confirmatory run started
First three jobs (pure s0, hybrid_middle s0, pure s1) launched on GPU 2 (UUID GPU-30fb9086, verified by UUID; only eric's processes on that card, ~11 GB each). Throughput with 3 stacked: ~0.44 s/step, i.e. ~75 min per 10k-step run. eric-headroom OK (5.3G, 240 tasks). The scheduler adds a second GPU only if one becomes idle (≥14 GB free, no other users). Estimated ~7.5 h on one GPU, ~4 h if a second GPU frees up.

### 2026-11-26 01:22 — §19 result: NO RESCUE (pre-registered rule)
All 16 runs finished rc=0 (GPU 2 and GPU 4; the scheduler only picked GPU 4 while it had no other users' processes; max 2 distinct GPUs). Readout: `results/mqar_conf_k8/summary.md`, figure `conf_k8.png`.
- R1: no failures; all 8 seed pairs used.
- Primary, hybrid − pure at N128 (test): mean −17.7 pp, 95% t-CI [−44.4, +9.0], sign-flip p = 0.164. CI upper < 10 → **NO RESCUE**. N256: −13.2 [−34.3, +7.9], p = 0.19; N64: −13.4 [−32.4, +5.6], p = 0.18.
- Per-seed N128 differences: −49.5, −11.5, +5.4, +12.6, −62.5, +27.2, −41.7, −21.6. The hybrid is bimodal: seeds 0, 4, 6 stall near 25–33% at N128 while the others reach 61–84%. Pure ranges from 56–89%.
- Caveat (pre-registered flag): 15/16 runs changed by more than 5 pp in validation N128 between 5k and 10k steps (pure +14 to +19, hybrid +3 to +14). The runs are not converged. The verdict holds for a 10k-step budget, not necessarily for the asymptote. Pure improved faster in the second half, so longer training is not expected to reverse the sign, but this was not tested.
- Conv-transformer control (§17 gate checkpoint, test set): 100.0% at every N from 4 to 256. The task is solvable, so the "no rescue" is not a task artefact.

### 2026-11-26 ~03:00 — §21 (exploratory, post hoc): the §19 hybrid's attention layer is dormant
`scripts/probe_attention.py` on the 16 §19 checkpoints (256 fresh prompts per N, seed stream 999, not the test set) → `results/probe/probe_k8_plain.csv`.
- Zeroing the attention layer's output changes hybrid accuracy by ≤ 3.5 pp at N32 and N128 in 7/8 seeds (seed 4: −19.5 pp at N32, −6.3 at N128).
- Attention from each '->' to the bound value token is near uniform (N128: ~0.005 per head vs 1/T ≈ 0.002; top-1 = bound value in ≤ 5% of queries, every head, every seed). No retrieval head formed in any seed.
- Control: zeroing the pure model's layer-4 GDN mixer costs 0–22 pp at N128 (seed 4: 87.9 → 65.6), so a middle layer is used when it is a GDN.
- Reading: the plain hybrid behaves as a 7-GDN-layer model; its single attention layer is never recruited. That explains NO RESCUE more directly than "attention does not help", and makes §20 (conv on that layer) the key test of whether recruitment can be made to happen.

### 2026-11-26 ~03:45 — §20 partial; §22 pre-registered and queued
§20 validation at 5k steps (seeds 0–5): seeds 3 and 2 reached ≈ 100% at N256 (seed 3 by step 1k; seed 2 jumped between 2k and 4k), seeds 0, 1, 4, 5 look GDN-like (N128 28–75%). This motivated §22 (recruitment probability vs GDN width, load mix, conv), pre-registered before any §22 run. Scheduler PID 257864 (`logs/sched_rec.log`), 40 runs × 5k steps, validation only. It shares GPUs 2/6 with the §20 scheduler; per-GPU load counts all of eric's jobs, so ≤ 3 jobs per GPU and ≤ 2 GPUs in total.

### 2026-11-26 04:18–04:24 — GPU OOM in 4 §20 jobs (my error: two schedulers raced)
When §20's first wave moved into test evaluation, the §22 scheduler launched onto the same GPUs, and the §20 scheduler launched seed 6 at the same moment. Each scheduler saw free memory before the other's new job had allocated. Result: §20 seeds 1, 2, 4 trained to 10k (final.pt is fine) but their test evals OOMed; seed 6 OOMed at startup. No §22 job failed (9/9 rc=0 so far). Fix: §22 scheduler stopped (its running jobs continue); `scripts/rec_chain.sh` waits for ≥ 20 GB free, reruns the 3 evals, then starts ONE scheduler for §20 seed 6 + the remaining §22 jobs with `--min-free-mib 20000` (bigN jobs peak at ~16.5 GB). §20's pre-registered analysis waits for all 8 seeds.

### 2026-11-26 ~11:40 — §20 and §22 results; mechanism; §23 launched
**§20 (pre-registered, test set):** conv-4 hybrid − pure at N128: mean +8.7 pp, 95% t-CI [−16.7, +34.2], sign-flip p = 0.44 → **INCONCLUSIVE**. N256: +23.3 [−10.7, +57.3], p = 0.14. The outcome is bimodal: seeds 2, 3, 4, 6 reach 100.0% at every N up to 256; seeds 0, 1, 5, 7 are GDN-like (N128 34–93%). A paired mean is a poor summary of an all-or-nothing outcome; this is reported, not used to change the verdict.
**Recruitment (§21 probe, attention-zeroing drop at N128 ≥ 20 pp):** §19 plain 0/8; §20 conv 4/8 (same seeds and data as §19; Fisher one-sided p = 0.038, exploratory). Recruited runs lose 90–99 pp when attention is zeroed: the attention layer does all of the retrieval.
**§22 (pre-registered):** A conv k8 4/10, B conv k64 0/10, C conv k8 N≥64 0/10, D plain k8 N≥64 0/10. B < A Fisher p = 0.043, Holm 0.13 → not shown. C and D never left chance (training only on N ≥ 64 is unlearnable in 5k steps), so those contrasts are floor-limited. In B the GDN alone reaches N128 ≥ 90% by step 1–2k; recruited A runs reach it at 2–3.5k.
**Mechanism (exploratory, `scripts/probe_offsets.py`):** in all 7 fully recruited conv-4 runs checked, the retrieval heads put 81–98% of their mass on offset +2 (';') or +3 (next 'M') from the bound key: the positions whose size-4 conv window spans both key and value. One partial recruit (§22-A s18, drop 55 pp) attends to the value token (+1) with mass 0.26. Not recruited: no structure.
§23 pre-registered (conv-2 offset prediction; dose-response over key width), scheduler PID 2128110, `logs/sched_rec2.log`.

### 2026-11-26 ~15:30 — §23 results (pre-registered)
**E, conv size 2 (mechanism prediction): SUPPORTED.** 2/10 runs recruited (s20, s28: 100.0% at N128 and N256; attention-zeroing drop 98.6 and 98.3 pp; both reached N128 ≥ 90% by step 1.5k). Each has exactly one retrieval head, and it sits at offset **+1** (the value token, the only position whose size-2 conv window holds key and value), with mass 0.89 and 0.90. No head at +2 or +3. With conv size 4, heads sat at +2/+3 (7/7 runs). Output `results/probe/offsets_E.txt`.
**F, dose-response: SUPPORTED.** Recruited vs GDN key width: 8 → 4/10 (§22 A), 16 → 0/10, 32 → 0/10, 64 → 0/10 (§22 B). Cochran–Armitage z = −2.83, one-sided p = 0.0023. Caveats: the trend rests entirely on width 8 vs the rest (exact Fisher 4/10 vs 0/30, one-sided p ≈ 0.002); width-8 seeds (10–19) differ from width-16/32 seeds (20–29). Width 16 is not explained by "the GDN wins the race": its GDN reaches N128 ≥ 90% only at 3.5–4.5k (later than the recruited width-8 runs at 1.5–3.5k), yet 0/10 recruited. Even a partly competent recurrent path suppresses recruitment.

## 2026-11-27 04:45 PST: §24 readout; §25/§26 launched
- §24 (pre-registered): P2 SUPPORTED. G 16/16 vs R 7/16; discordant 9:0; McNemar p = 0.0020, Holm 0.0039.
- §24 P3 NOT SHOWN: G64 1/10 vs B 0/10, p = 0.50. The head start does not overcome a k64 GDN.
- R recruitment at 10k: 44% [23, 67]. G recruited during the freeze in 13/16 runs.
- Compute audit at the user's request ("cheap runs first ... we dont want to waste gpu hours"):
  - the agenda was cut from about 105 to 41 runs for this tier;
  - see `reports/RESEARCH_AGENDA.md` §4.
- Added `train.freeze_attn_steps` and `train.snapshot_steps`. GPU check: attention unchanged (7 tensors) and GDN changed (91 tensors) after 3 steps.
- Zero-GPU check: validation N128 accuracy predicts recruitment weakly (k8, n = 28): AUC 0.64 at 1k steps, 0.83 at 3k.
- 04:38: the §25 (V1, 25 runs) and §26 (V2 swap, 16 runs) scheduler started (`logs/sched_rec4.log`).

## 2026-11-27 13:00 PST: §25/§26 readout; §27 queued
- §25 Q1 SUPPORTED: attention freeze 0/1k/2k → 4/10, 1/10, 0/10; trend p = 0.0082, Holm 0.016.
- §25 Q2 SUPPORTED: GDN frozen at init for the whole run → 5/5 vs 4/10; p = 0.042.
- §26 reruns do not reproduce (3/4): the outcome flips under GPU floating-point nondeterminism, with losses differing by about 1e-5 at step 50. The init/data swap is MIXED.
- §26 early mass@+2/+3 AUC: 0.61 at 1k steps, 0.82 at 2k, 0.96 at 3k (exploratory; 2 positives).
- Probe bug fixed in `analyze_rec4.py`: `g.drop` resolved to the DataFrame method; it now uses `g["drop"]`.
- Queued §27: 8 reruns each of seeds 13 and 12, testing per-seed propensity.
- 14:12 PST: user asked to use one GPU for now. Stopped the §27 scheduler and the two newest jobs on GPU 4 (r2 reruns, about 3 min in; partial dirs removed). Restarted with --max-gpus 1 --gpus 5, which runs 2 at a time. §27 is now expected around 18:30.
- 23:45 PST: the §27 scheduler sat idle 16:20–23:40. It was pinned to GPU 5 and other users took that GPU over, and the pin kept it from moving. Restarted with --max-gpus 1 and no pin, so it takes any one idle GPU. 4/16 reruns done.
- 01:45 PST 11-28: §27 r2 reruns OOM-crashed at 00:47. Another user filled GPU 3 right after launch. Added scripts/rec5_finish.sh, which retries missed jobs (at most 2 passes, headroom-checked, 1 GPU), then probes and runs scripts/analyze_rec5.py.

## 2026-11-28 05:10 PST: §27 readout
- Seed 13: 8/8 reruns recruited. Seed 12: 0/8. Pre-registered Fisher p = 0.0002.
- Reruns are partly bit-identical. Distinct trajectories: 6/6 vs 0/3, p = 0.012. Logged as a deviation.
- Conclusion: seeds carry a strong propensity, and nondeterminism flips only borderline seeds (seed 11).
- The pooled early-prediction AUC (0.93 at 1k steps) is confounded by seed identity and duplicates; treated as not informative.

## 2026-11-28 06:35 PST: progress report; queue on one GPU
- Progress report: `reports/PROGRESS_REPORT_2026-11-28.md`; figure `results/recruitment/race.png`.
- Queue, chained so only one GPU and one scheduler are ever in use:
  1. §28 (two attention layers, 10 runs), running since 05:18;
  2. §29 (k64 GDN never trained, 5 runs);
  3. §30 stage 1 (DeltaNet k8 + GLA k16, 16 runs).
  Each step has an automatic retry (at most 2–3 passes, headroom-checked), probe and summary.
- Code:
  - arch `multi_<i>_<j>`;
  - `model.recurrent_mixer` ∈ {gdn, deltanet, gla, mamba2}, where mamba2 needs `mamba_ssm`, which is not installed;
  - the probe records per-layer ablations for multi-attention models.
- GPU smoke test (on GPU 2, already ours): DeltaNet k8 OK. GLA needs a key width ≥ 16. Mamba2 falls back to a pure-PyTorch path and runs out of memory.

## 2026-11-28 09:10 PST: §28 result (two attention layers)
- 10/10 runs finished (rc=0) on one GPU, 05:18–09:07. Probed with per-layer ablations.
- **R1 NOT SUPPORTED:** multi_4_6 recruited 4/10 vs A 4/10; one-sided Fisher p = 0.68 (independent-race prediction 64%).
- Each recruited run uses exactly one layer: L4 in 1 run, L6 in 3, with 0 redundant. Winner-take-all holds among attention layers too.
- The recruiting seeds overlap A's in 3 of 4 (outcome agrees for 8/10 seeds).
- §29 (k64 with the GDN never trained) starts automatically via `rec7_after6.sh`.

## 2026-11-28 14:03 PST: §29 result (k64 GDN never trained)
- Runs: 5/5 finished (rc=0), 12:17–14:25. They waited about 3 h (09:09–12:17) for an idle GPU.
- **S1 SUPPORTED:** k64 GDN-off recruited 1/5 vs k8 GDN-off 5/5; one-sided Fisher p = 0.024.
- Exploratory: with attention zeroed, k64 GDN-off still reaches 63–87% at N128 in the 4 non-recruited runs, vs ≤ 2% for k8 GDN-off.
  - The network learns to read and write a frozen random wide delta-rule memory, so it remains a competitor.
  - This resolves the claim-6 puzzle.
- §30 (DeltaNet k8, GLA k16; 16 runs) launched 14:03 on GPU 2 via `rec8_after7.sh`.

## 2026-11-28 18:55 PST: §30 stage 1 result; stage 2 launched
- 16/16 runs rc=0 (14:03–18:50). DeltaNet k8 recruited 0/8, GLA k16 0/8; all runs bimodal (drops ≤ 1 pp).
- Full-model N128 accuracy: GLA 0.89–0.97; DeltaNet 0.33–0.57.
  - DeltaNet is weaker than GDN k8 yet never recruits. Under a pure race this is a challenge; recorded in the plan.
- Per the gate, both mixers go to stage 2. Pre-registered in the plan before launch: 2k-step freeze, 16 runs, `configs/rec9_jobs.json`.
- Launched `scripts/rec9_stage2.sh`: one GPU, headroom-checked, 3 passes max. Its analysis code was dry-tested on the stage-1 CSV.

## 2026-11-29 ~00:30 PST: §30 stage 2 result (logged 2026-12-01; the session was idle in between)
- 16/16 runs finished. One run needed the pass-2 retry. The probe returned rc=0.
- GLA k16, freeze vs no freeze: 8/8 vs 0/8; McNemar p = 0.0039, Holm 0.0078. **SUPPORTED.**
- DeltaNet k8, freeze vs no freeze: 0/8 vs 0/8; p = 1. **NOT SUPPORTED.** Attention fails to form even during the freeze, against the pre-registered race prediction.

## 2026-12-01 ~18:30 PST: DeltaNet diagnostic, and §31 pre-registered
- Init diagnostic (exploratory): DeltaNet's output is about 7× larger than GDN's or GLA's (it has no output gate), and the gradient reaching attention is about 5–8× smaller. Table in plan §31.
- Code: `recurrent_out_scale` (default 1.0) is applied after LayerStackLM's global init.
  - A first attempt scaled it inside the DeltaNet constructor, where the global init silently overwrote it. Caught by the diagnostic before any run.
- §31 is 16 runs on one GPU.

## 2026-12-01 22:45 PST: §31 result
- 16/16 runs rc=0 (18:00–22:30) on one GPU. The probe returned rc=0, and the GPU is released.
- U1 3/8 vs 0/8, p = 0.125 (Holm 0.25): NOT SUPPORTED. U2 0/8 vs 0/8: NOT SUPPORTED.
- DeltaNet remains a counterexample to the race account; output scale at most contributes partly.
- Design lesson: the no-freeze arm should have been conditional on U1, which would have saved about 1.2 GPU-hours. Future arms that only matter if a primary test holds will be gated.
- Nothing is queued. Further DeltaNet work waits for user review.

## 2026-12-01 ~23:15 PST: §32 clean early-warning test launched (user: "go ahead")
- Pre-registered in plan §32 before launch: 20 fresh seeds (100–119), config A plus snapshots.
  - Primary: `mass23` AUC at step 2000. Secondary: step 1000. Holm.
- Config verified identical to `A_conv_k8.yaml` apart from `snapshot_steps`.
- `scripts/analyze_rec11.py` dry-run on the §26 data reproduces the §26 AUCs (0.61 / 0.82 / 0.96 at 1k / 2k / 3k).
- `scripts/rec11_chain.sh`: one GPU, headroom-checked, ≤ 3 passes. Then the final probe, the snapshot probe and the analysis.

## 2026-12-02 05:20 PST: §32 result
- 20/20 runs rc=0 (22:58–05:15) on one GPU. Probes rc=0.
- **E1 and E2 NOT SUPPORTED** (`mass23` AUC 0.64 at 2k, 0.68 at 1k). Recruited 8/20.
- Found: 4/8 recruited runs attend at +1 (the value token), not +2/+3. `mass23` misses them, so claim 3 is corrected to "+1..+3 under conv-4".
- Exploratory (post hoc): mass over +1..+3 gives AUC 0.77 at 2k. There are no false alarms at any step, but onset varies from < 1k to > 3k steps.
- Code: `probe_snapshots.py --offsets` (default 2 3, so earlier results are unchanged). Extra GPU use: one offset probe and one snapshot re-probe, about 15 min on GPU 2, now released.
- Nothing queued.

## 2026-12-02 ~05:50 PST: §33 (no GPU)
- Pre-registered in the plan, then computed from the existing §32 snapshot CSV.
- F1 SUPPORTED: AUC 0.76, p = 0.029 at step 1000.
- Sensitivity: excluding the one run already switched on gives p = 0.06. Restricting to pre-onset runs at 1500 / 2000 gives AUC 0.95 / 0.92 (p = 0.001 / 0.007).
- After onset, the recurrent-path retrieval of recruited runs collapses: 16.7% → 2.1%.

## 2026-12-02 ~07:00 PST: GPU rule change, and V8 (§34) built and pilot launched
- User rule: do not run processes on GPUs that are already occupied.
  - `run_experiments.py` no longer stacks onto a GPU with other users' processes. Previously it did if one of my jobs was already there.
  - New `scripts/idle_gpu.sh` returns only fully idle GPUs, for probes.
  - Earlier chain scripts picked probe GPUs by free memory alone. Not used from now on.
- V8 code:
  - `MQARConfig.variant` ∈ {recall, class, shift}. The recall path is verified byte-identical: same val file md5, same training stream.
  - Unit tests in `tests/test_mqar_variants.py` (3 passed; existing MQAR tests 15 passed).
  - Validation data in `data/mqar_{class,shift}/`.
  - The probe is variant-aware and adds `acc_gdn3_off`, the matched-depth control.
- §34 pre-registered: pilot gate, then ≤ 18 runs. Pilot: 2 runs on one idle GPU.

## 2026-12-02 10:31 PST: V8 pilot result, and shift stage 1 launched
- Pilot (GPU 3, idle): shift PASS (0.886 at N8), class FAIL (0.099 at N64; learned only at small N).
- Stage 1: 9 shift runs. The probe of the V8 runs and the re-probe of the 30-run recall arm (adds `acc_gdn3_off`) run only on a fully idle GPU.
- The re-probe of the recall arm must reproduce the earlier outcomes (12/30). This will be checked.

## 2026-12-02 10:52 PST: V8 stage-1 result (shift)
- 9 runs rc=0 (each about 5 min). Probes ran on idle GPU 3, which is now released. The recall re-probe reproduces 12/30.
- W1 recall 12/30 vs shift 1/10, p = 0.082: NOT SUPPORTED, but uninterpretable. Only 3/10 shift runs learned the task by 5k steps; 5 stayed at chance.
- The one-seed pilot gate was inadequate. Paused for redesign (§34b); user review first.
- Compute used for V8 so far: 11 short runs plus probes, under 1 GPU-hour.

## 2026-12-02 ~11:15 PST: §34b pre-registered and pilot launched (user: "yeah go for it", option b)
- 20k steps. Class primary load N32. The recall arm is the §24 R control (10k).
- Gate: 3/3 seeds learn. Pilot: 6 runs on one idle GPU.

## 2026-12-02 ~12:05 PST: §34b pilot result, both gates FAIL
- 6 runs × 20k steps on idle GPU 3 (rc=0, about 50 min). The GPU is released.
- Class at N32: [0.18, 1.00, 0.32]. Shift at N8: [0.50, 0.18, 0.99]. Each needed 3/3 ≥ 0.50, so both FAIL.
- Stage 1 was not launched and W1b was not tested, as pre-registered. Learning is abrupt, with seed-dependent onset spread from about 5k to more than 20k steps.
- Compute for V8 in total: 11 runs at 5k, 6 runs at 20k, plus probes; about 2 GPU-hours.
- Paused for the user's decision.

## 2026-12-03: V8 stopped (user: "stop v8"); cache cleanup; V7 started
- V8 is closed with claim 17 as it stands. No further V8 runs. Pilot checkpoints are kept.
- Cleanup (caches only; no checkpoints or results touched):
  - `uv cache clean`: 6.5 GiB. First checked that no venv symlinks into it; the icl2 venv still imports torch, transformers and fla.
  - `~/.triton/cache`: 0.7 GB.
  - `__pycache__` and `.pytest_cache` in both worktrees: 0.1 GB.
  - The HF cache holds other projects' models and was not touched.
- V7 (audit of public pretrained hybrids) is pre-registered as §35 before any probing. Downloads started.
- V7 setup:
  - Downloaded 6 base checkpoints, about 35 GB, into the HF cache.
  - Added `pyarrow` to the icl2 venv; it reads the cached wikitext parquet files.
  - `scripts/v7_audit.py`: one model per call; zeroes mixer outputs with hooks.
  - `scripts/analyze_v7.py`: the readout for §35. Dry-run on synthetic data; `to_markdown` replaced to avoid a `tabulate` dependency.
  - `scripts/v7_chain.sh`: wait for a fully idle GPU (headroom and 1-GPU checks, 24 h limit) → smoke test on LFM2 (gate: intact N16 ≥ 0.5) → 6 models → analysis.
  - Tokenisation checked for all 6 models: prompts are token prefixes, and the longest prompt is 2231 tokens.
- At launch, all 7 GPUs were occupied by other users, so the chain is waiting.
