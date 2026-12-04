# Progress report: which in-context learning mechanism does a hybrid acquire?

*First written 2026-11-28; updated 2026-12-03. Covers plan §19–§34b (2026-11-25 to 2026-12-02). Branch `mqar-validation`; nothing is committed.*

## The short version

We asked whether one attention layer helps a Gated DeltaNet (GDN) on associative recall. On average it doesn't: the pre-registered §19 result was NO RESCUE. Looking at individual runs showed why the average misleads: **the attention layer is either fully used or not used at all.** When used, the hybrid is perfect up to 256 key–value pairs. When not, it is no better than the pure GDN.

That turned the project into a new question. **When a model has two ways to learn in context (a recurrent memory and attention), what decides which one it learns?**

We now have pre-registered evidence that the answer is **a race early in training.** The recurrent path and the attention circuit compete for the same retrieval signal, and whichever becomes useful first keeps it. Every intervention on GDN hybrids moved the outcome in the direction the race predicts:

![race](../results/recruitment/race.png)

**Since 11-28, three limits:**
- **The race holds for GLA but not for plain DeltaNet.** With DeltaNet, attention never wins, even with a head start or a rescaled output (claims 13–14).
- **Early prediction is only moderate.** The attention signature switches on anywhere from under 1k to over 3k steps (claim 15). The best early predictor, a lagging GDN path at step 1k, reaches AUC 0.76 (claim 16). Claim 16 is also the most direct evidence for the race so far.
- **We could not yet test whether the winner depends on the task.** At this model size the two new tasks are learned unreliably (claim 17).

Your decision is needed on V8 (below).

## Findings

**"Recruited"** means that zeroing the attention layer's output costs at least 20 pp of accuracy at N = 128. All models are d = 256 with 8 layers, on multi-query associative recall (MQAR) with GDN key width 8 unless stated.

| # | Claim | Evidence | Status |
|---|---|---|---|
| 1 | A plain GDN+attention hybrid never uses its attention layer. | 0/8 seeds; ablating attention costs ≤ 6 pp (§19, §21). | Established |
| 2 | A short causal conv on attention q/k/v makes recruitment possible, and it is all-or-nothing. | 8/18 recruited; recruited runs reach 100% at every N ≤ 256 (§20, §22). | Established |
| 3 | Mechanism: the conv fuses key and value into one token, and attention does a one-hop lookup on it. | Conv-4 heads attend at +2/+3 from the key (10/10 heads in the first sample). **Pre-registered:** conv-2 heads should sit at +1, and they do (§23). **Correction (§32):** in 20 fresh seeds, 4/8 recruited runs attend at +1. Conv-4 allows +1..+3, every position whose window holds both key and value. | Established (description corrected) |
| 4 | A stronger recurrent path suppresses recruitment. | GDN key width 8/16/32/64 → 4/10, 0/10, 0/10, 0/10; trend p = 0.002 (§23). | Pre-registered, supported |
| 5 | A head start for attention (freezing the GDN for 2k steps) makes recruitment near-certain. | 16/16 vs 7/16; 9:0 discordant pairs; McNemar p = 0.002 (§24). | Pre-registered, supported |
| 6 | …but not against a wide GDN, even an untrained one. | k64: 1/10 vs 0/10, p = 0.50. During the freeze, k8 recruits in 13/16 runs and k64 in 0/10, although both GDNs are random at that point (§24). | Pre-registered, not shown. **Puzzle resolved by claim 12.** |
| 7 | **Mirror test:** delaying attention suppresses recruitment, even with its training steps matched. | Attention frozen 0/1k/2k steps → 4/10, 1/10, 0/10; trend p = 0.008 (§25). | Pre-registered, supported. **New.** |
| 8 | With no trainable competitor, attention is always learned. | GDN frozen at its random initialisation for the whole run: 5/5 vs 4/10, p = 0.04 (§25). | Pre-registered, supported |
| 9 | The outcome depends on the seed; GPU noise only matters near the boundary. | Exact reruns: seed 13 recruits in 6/6 distinct runs, seed 12 in 0/3; p = 0.012. Seed 11 flipped between two identical runs (§26, §27). | Pre-registered (with a deviation, below) |
| 10 | Early validation accuracy is a poor predictor of the outcome. | AUC 0.64 at step 1k, 0.83 at 3k (28 runs). The attention-signature predictor is still open (§26). | Exploratory |
| 11 | **A second attention layer does not help; attention layers are winner-take-all too.** | Two layers (4 and 6) recruit 4/10, the same as one layer's 4/10 (p = 0.68; an independent race per layer predicts 64%). Every recruited run uses exactly one layer, never both (§28). | Pre-registered, R1 not supported. **New.** |
| 12 | **A wide GDN competes even with random, frozen weights: the network learns to use it as a memory.** | k64 with its GDN never trained: 1/5 recruited vs 5/5 for k8 (p = 0.024). With attention off, these k64 models still score 63–87% at N128, vs ≤ 2% for k8 (§29). | Pre-registered, supported; mechanism exploratory. **New.** |
| 13 | **The race generalises to GLA but not to plain DeltaNet.** | GLA k16: attention never wins without help (0/8), but always wins with a 2k-step head start (8/8; McNemar p = 0.004, Holm 0.008). DeltaNet k8: 0/8 without help, and still 0/8 with the head start. Attention fails to form even while DeltaNet is frozen (§30). | Pre-registered: GLA supported, DeltaNet **not supported**. First result against the race's generality. |
| 14 | **Shrinking DeltaNet's large initial output does not rescue attention.** | DeltaNet's ungated output starts about 7× larger than GDN's, and attention's gradient about 5–8× smaller. Scaling it to GDN's size: with the head start 3/8 (vs 0/8; p = 0.125); without it 0/8 (§31). | Pre-registered, not supported. DeltaNet remains a counterexample. |
| 15 | **The attention signature is a precise but late warning; the outcome is often not visible by 40% of training.** | 20 fresh seeds, 8 recruited. Pre-registered predictor (+2/+3 mass) at step 2k: AUC 0.64, p = 0.17, not supported; it missed runs using +1. Post hoc +1..+3 mass: never fires in non-recruiting runs, but switches on between < 1k and > 3k steps (4/8 by 2k) (§32). | Pre-registered, not supported; structure exploratory. **New.** |
| 16 | **Attention switches on in runs whose recurrent path is lagging, and the recurrent path then gives up retrieval.** | GDN-only accuracy at step 1k is lower in runs that later recruit (AUC 0.76, p = 0.029; p = 0.06 excluding one run already switched on). Among runs not yet switched on: AUC 0.95 at 1.5k, 0.92 at 2k. After onset GDN-only accuracy falls from 17% to 2% (§33, no new training). | Pre-registered, supported (narrowly); observational. **New.** |
| 17 | **Task dependence (V8) is untested: at this model size the new tasks are learned unreliably.** | Two new in-context tasks: *class* (map a new member of a class to that class's label) and *shift* (infer y = x + b from examples, query unseen x). At 5k steps, shift was learned in 3/10 runs, so the pre-registered comparison with recall (12/30 vs 1/10, p = 0.082) is uninterpretable (§34). Redesign at 20k steps with a 3-seed gate (§34b): class at N32 [0.18, 1.00, 0.32], shift at N8 [0.50, 0.18, 0.99]; both FAIL. Learning is a sudden jump whose step varies with seed, from about 5k to over 20k. The 3 shift runs that learned at 5k use different paths: attention, the GDN layer just before it (layer 3), and neither. | Pre-registered; the main test was **not run** (gate failed). Descriptive. **New.** |

### How to read this
- Claims 5, 7 and 8 together rule out the simplest alternative, "the attention circuit is just hard to learn". Attention is learned every time it has no competitor, and it loses whenever the GDN gets a lead.
- Claims 4, 6 and 12: capacity matters even without training. A random wide delta-rule memory is usable as soon as the layers around it learn to address it, so a wide GDN is a fast competitor from step 0.
- Claims 13–14: the race is not universal. GLA behaves like GDN; plain DeltaNet blocks attention even when frozen and rescaled, and we don't yet know why.
- Claims 15–16: runs where the GDN path lags early tend to recruit attention, which supports the race, but early prediction is only moderate (AUC 0.76 at step 1k).
- Claim 17: the question "does the winning mechanism depend on the task?" is still open. Our small models do not learn the new tasks reliably enough to answer it.
- Side observation (§34, recall arm): in 5 of 30 recall runs, zeroing GDN layer 3 (just before attention) costs ≥ 20 pp. So even on recall, retrieval sometimes runs through a recurrent layer rather than attention.

### Where this stands in the literature
See `reports/Attention recruitment in hybrid models.md`.
- Shen et al. 2026 ("Competing Learning in Hybrid Architectures") report the competition and the GDN-freeze fix at the population level, so claim 5 replicates their result.
- New relative to that work:
  - the mirror test (7) and the no-competitor bound (8);
  - outcomes as per-seed probabilities (2, 9);
  - the capacity dose-response, and the untrained-GDN effect (4, 6);
  - the mechanistic signature confirmed by a prediction made in advance (3).
- Claim 1 contradicts the "hybrids naturally delegate retrieval to attention" view of Bick et al. 2025.

## Deviations and process problems (all logged in `EXPERIMENT_LOG.md`)
- **§27: the reruns were not independent.** Many GPU reruns came out bit-identical, so the pre-registered Fisher p = 0.0002 overstates the evidence. On distinct trajectories it is p = 0.012, and the conclusion stands.
- **The early-warning AUC of 0.93 is withdrawn.** It came from pooling duplicated reruns of two seeds with opposite outcomes, so it largely measured which seed a run was.
- **§26 changed the description, not the rates.** Exact reruns can flip, so we no longer describe individual seeds as "winners", except as propensities (claim 9).
- **Scheduler problems that cost wall time, though no GPU hours were wasted:**
  - On 11-27 the §27 scheduler was pinned to one GPU that other users then filled, and it sat idle for about 7 hours. It now takes any one idle GPU.
  - Two §27 runs crashed with out-of-memory when another user filled a GPU just after launch. They were retried automatically.
  - (Earlier, 11-26) two schedulers raced and four §20 evaluations were lost and rerun.
- **Code bug:** a column-access bug in `analyze_rec4.py` was fixed before the readout.
- **§31: an arm ran that should have waited for the primary test.** The no-freeze arm only mattered if the freeze arm succeeded, and it didn't, so about 1.2 GPU-hours were wasted. Arms like this now wait for their primary test.
- **§31: the first version of the output scaling had no effect.** The global initialisation overwrote it. A diagnostic caught this before any run.
- **§32: the pre-registered predictor was too narrow.** It measured only offsets +2/+3, but 4 of 8 recruited runs use +1. The pre-registered result stands (not supported). Claim 3 is corrected, and the +1..+3 reanalysis is labelled post hoc.
- **Scheduler, 12-02:** when one of my jobs was already on a GPU, the scheduler would add more jobs to it even if other users were also on it. Fixed: it now refuses any GPU that other users occupy, as you asked.
- **§34: a one-seed pilot was an inadequate gate.** Shift passed on one seed but was learned in only 3/10 runs. The redesign (§34b) used a 3-seed gate, which caught the problem after 6 runs.

## Compute
- The recruitment study is now 269 training runs and about 192 job-hours of training (from `train_seconds` in run metadata; probes are not counted).
- Up to §27: 169 runs, 135 job-hours, about 70 GPU-hours (jobs ran 2 per GPU).
- §28–§34b: 100 runs, 57 job-hours, run 2–3 per GPU on one GPU. Of these, V8 used 17 runs and about 2 GPU-hours.
- At your request I audited the plan before the cheap tier. It cut about 105 planned runs to 41 by reusing controls, shrinking grids and using snapshots instead of fresh seeds.
- Since 11-27 everything runs on **one GPU at a time**, as you asked. Since 12-02 it runs only on GPUs no one else is using.

## Running now
Nothing. The GPU is released.

## Waiting for your decision (V8)
1. **Stop V8 here** and report claim 17 as it stands. *(Recommended.)*
2. **Train until learned:** stop each run a fixed number of steps after it first reaches 0.9, with a cap of about 40k steps. Needs a new pre-registration; about 3–4 GPU-hours.
3. **Make the tasks easier** (fewer classes, smaller shifts), then run a new 3-seed pilot (about 45 min).
4. **Quick exploratory probe** of the two runs that clearly learned (class seed 11, shift seed 12): which path carries the task? A few minutes.

## Later (needs approval)
- Language-model-scale hybrids (V6), and an audit of public pretrained hybrids (V7, needs downloads).
- Why plain DeltaNet blocks attention (claims 13–14).
- Update `reports/FINAL_REPORT.md`, and remove the chain scripts.

## Files
- Plan with pre-registrations and results: `IMPLEMENTATION_PLAN.md` §19–§34b.
- Log: `EXPERIMENT_LOG.md`.
- Agenda: `reports/RESEARCH_AGENDA.md`.
- Literature: `reports/Attention recruitment in hybrid models.md`.
- Readouts: `results/rec/`, `results/rec3/`, `results/rec4/`, `results/rec5_summary.md` … `results/rec12_summary.md`, `results/rec11_summary_m123_exploratory.md`, `results/rec12_v8_summary.md`.
- V8 pilot curves: `logs/rec13_pilot.log`.
- Figure: `results/recruitment/race.png` (`scripts/fig_progress.py`).
