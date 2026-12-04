# Research agenda: which in-context learning mechanism does a hybrid acquire?

*Draft, updated 2026-11-27 PST. §24 was still running when this was written; its lines are filled in after the pre-registered readout.*

## 1. The big question

Hybrid language models (Jamba, Zamba, Samba, Nemotron-H, Qwen3-Next and GDN hybrids) add a few softmax-attention layers to a recurrent backbone. The usual justification is that attention does the exact retrieval that a fixed-size recurrent state can't. That justification assumes training actually routes retrieval through the attention layers.

**Question.** When a model contains two mechanisms for in-context learning, a recurrent memory and an attention layer, and either could solve the task, what decides which one it learns? Is the outcome set by the architecture, or by chance during training?

**Link to in-context learning.**
- MQAR is an in-context learning task. The key–value bindings exist only in the prompt.
  - Arora et al. (Zoology) use associative recall to explain the in-context learning gap between recurrent models and transformers.
  - Olsson et al. treat lookup circuits (induction heads) as a core mechanism of in-context learning.
- Both paths in a hybrid learn in context.
  - The GDN writes the pairs into a compressed state. Its delta-rule update resembles a gradient step on the prompt (von Oswald et al.). It can be learned gradually but runs out of capacity as the prompt grows.
  - Attention does exact lookup with no capacity limit, but its circuit is harder to discover.
- The race is therefore a competition *within* in-context learning. It is a counterpart to known results on in-context vs in-weights learning:
  - Chan et al. 2022 show the two competing.
  - Singh et al. 2023 show in-context learning can appear and then vanish ("transient").
  - Induction heads form in abrupt, seed-dependent phase transitions.
- Scope: everything up to V7 is retrieval. V8 extends the claim to in-context learning that requires inferring a rule from examples.

## 2. The claim we want to establish

**Thesis (the "recruitment race").** Whether attention gets used is settled by a race early in training. The recurrent path and the attention circuit compete for the same retrieval signal. Whichever becomes useful first captures the gradient, and the other stays dormant. The race predicts five things:

| # | Prediction | Status |
|---|---|---|
| H1 | **Bistable outcome with a per-seed propensity.** Each run ends up either fully recruited or dormant. | Observed (§20, §22). §27: seed 13 recruits in 6/6 distinct reruns and seed 12 in 0/3 (p = 0.012). GPU numerical noise flips only borderline seeds (seed 11, §26). The configuration sets the rate, the seed tilts it. |
| H2 | **Capacity dose-response.** A stronger recurrent path makes recruitment less likely. | Confirmed (§23: k8 4/10, k16 0/10, k32 0/10, k64 0/10; trend p = 0.0023). |
| H3 | **Head-start causality.** Slowing the recurrent path early raises recruitment. | **Supported at k8** (§24: 16/16 vs 7/16, p = 0.002). **Not at k64** (1/10): an *untrained* wide GDN still suppresses recruitment. |
| H4 | **Symmetry.** Slowing the attention path early lowers recruitment. | **Supported** (§25: 4/10 → 1/10 → 0/10, trend p = 0.008). With no competitor, 5/5 recruit. |
| H5 | **Early lock-in.** The outcome is fixed early and can be read from early training signals. | Unresolved. AUC 0.61 at 1k steps and 0.82 at 2k on V2 alone (2 positives). The pooled §27 AUC is confounded by seed identity. A clean test needs many distinct seeds. |

The thesis is useful beyond MQAR if two more things hold:

- **G1 (other mixers):** the race appears with other recurrent mixers.
- **G2 (language modelling):** it appears in real language-model training, where attention reliance varies across seeds and falls as recurrent state size grows.

**What is new relative to the literature** (see `reports/Attention recruitment in hybrid models.md`):
- Shen et al. show the competition and the freeze fix at the population level.
- Our contributions are:
  - the outcome as a per-seed probability;
  - the capacity dose-response;
  - the symmetric prediction (H4);
  - lock-in and early prediction (H5);
  - where the lottery comes from (initialisation or data order).

## 3. Verification tasks

The tasks are ordered by how much each would strengthen the claim per GPU-hour. Each gets a pre-registration in `IMPLEMENTATION_PLAN.md` before its first run. Costs assume the §22 setup: d256, 8 layers, about 30 min per 5k-step run at 4 runs on 2 GPUs.

### V1. Symmetric intervention: freeze the attention, not the GDN (tests H4). About 3 h.
- **Arms (10 seeds each):**
  - `freeze_attn_steps` ∈ {0, 1000, 2000}, with the k8 conv-4 hybrid.
  - An "attention-only head start" upper bound: GDN frozen for all of training.
- **Prediction:** recruitment falls as the attention freeze gets longer (Cochran–Armitage, one-sided).
- **Upper bound:** the fully frozen-GDN arm recruits at least 9/10, which shows the attention circuit is learnable whenever it has no competitor.
- **Falsifier:** no fall. Recruitment would then be limited by how hard the attention circuit is to find, not by competition.
- **Code:** a `freeze_attn_steps` flag mirroring `freeze_gdn_steps`, about 10 lines.

### V2. Where does the lottery live: initialisation or data order? (H1). About 4 h.
- **Design:** a 5 × 5 grid of init seed × data-order seed (25 runs, k8 conv-4, 5k steps), using separate RNG streams for init and the data stream.
- **Analysis:** a logistic model of recruitment on init and data factors, plus the share of variance from each (exact permutation test on row and column effects).
- **Readings:**
  - Init dominates: a "winning ticket" in the attention weights. Then test whether we can identify it at step 0 (for example the initial q·k alignment at offset +2/+3).
  - Data dominates: early batch composition decides the race.
  - Interaction only: chaotic dynamics.
- Nobody has reported this decomposition for circuit formation in hybrids.

### V3. Early lock-in and prediction (H5). About 4 h of training plus analysis.
- **Prediction step:** train 20 fresh seeds, saving checkpoints every 250 steps. At each checkpoint, log the attention-ablation drop and each head's mass at offset +2/+3.
- **Pre-registered predictor:** the maximum head mass at +2/+3 at step 1000 predicts final recruitment with AUC ≥ 0.8.
- **Branching test:** from 6 seeds (3 recruited and 3 dormant), fork at steps 250, 500, 1000 and 2000 with 4 new data orders each.
- **Lock-in step:** the earliest fork step after which every branch matches its parent's outcome.
- **Why it matters:** a cheap early-warning signal for practitioners ("your attention layer won't be used, restart or intervene") is a practical payoff.

### V4. Other recurrent mixers (G1). About 6 h.
- **Mixers:** Mamba2 and plain DeltaNet. Both are available in `fla`.
- **Design:** for each, the conv-4 hybrid at two state sizes (small, large), 10 seeds each, giving 40 runs.
- **Predictions:**
  - bistability appears for both mixers;
  - recruitment is lower at the larger state, the same direction as H2.
- **Falsifier:** recruitment near 100% or near 0% for both sizes. That would make the race a GDN-specific effect.

### V5. Placement and redundancy. About 3 h.
- **Arms:**
  - attention at layer 2 vs 4 vs 6;
  - two attention layers instead of one.
- **Prediction:** if each attention layer races independently with recruitment probability p, then two layers recruit with probability about 1 − (1 − p)². Earlier placement may change p.
- **Why it matters:** this connects to how real hybrids choose a ratio, and to distillation work that keeps only a few attention layers (Jet-Nemotron / PostNAS).

### V6. Language-model scale (G2). The expensive one: about 1–2 GPU-days.
- **Models:** about 60M-parameter GDN hybrids (1 attention layer in 12), trained on about 1B tokens of FineWeb-Edu. Use 4 seeds × 2 GDN state sizes, giving 8 runs.
- **Measurements:** ablate attention and compare the drop on:
  - (a) synthetic in-context recall probes: phonebook lookup, copying, needle retrieval;
  - (b) ordinary perplexity.
- **Predictions:**
  - seed-to-seed variance in the recall-ablation drop is large compared with the variance in perplexity;
  - the drop is smaller at the larger state.
- **Pilot first:** 1 seed per size, to check that attention reliance is measurable at all.

### V7. Audit of public pretrained hybrids. No training, but needs model downloads (user approval).
- **Method:** zero each attention layer, one at a time, in public hybrids (Zamba2, Hymba, RecurrentGemma, a GDN hybrid if one is released). Measure recall-heavy vs general tasks.
- **Question:** do dormant attention layers exist in the wild? Where one model family has several sizes or retrained seeds, does reliance vary?

### V8. Which mechanism wins, across a family of in-context learning tasks. About 8 h.
- **Setup:** the same hybrid (k8, conv-4) and training recipe, with 10 seeds per task. Each task goes from pure lookup towards pure inference:
  1. **Associative recall** (MQAR): exact lookup.
  2. **Few-shot classification with bursty data**, in the style of Chan et al. 2022: the item–label mapping is given in context and has to be applied to a new query.
  3. **In-context linear regression** (Garg et al. 2022): fit a function from examples. The delta rule is already a natural algorithm for this.
- **Measurements:** for each run, ablate attention and, separately, the GDN layer at the same depth (matched-depth control). This gives the share of in-context performance that depends on each path.
- **Predictions:**
  - attention is recruited most on recall, the GDN carries regression, and classification falls in between;
  - the seed lottery (bimodal outcomes) is strongest where both paths can solve the task.
- **Falsifier:** recruitment is the same across tasks. The race would then reflect the architecture, not what the task needs.
- **Payoff:** this turns "a seed lottery in MQAR" into a claim about how hybrids split in-context learning between their two memory systems.

## 4. Compute plan (audited 2026-11-27: cheap first, each run justified)

**Rule.** Every run must feed a pre-registered test or decision. We reuse existing runs as controls wherever the configuration matches, and a phase starts only after the previous phase's results justify it.

**Already done at zero GPU cost.** Early validation accuracy is a weak predictor of recruitment: AUC 0.64 at step 1000 and 0.83 at step 3000, over 28 k8 conv runs. A cheap early warning therefore needs a mechanistic signal, which is what V3's snapshots provide.

| Tier | Task | Runs | Approx. wall time on 2 GPUs | Savings vs first draft |
|---|---|---|---|---|
| **Now** | §24 remaining (G64 seeds 16–19) | 4 | <1 h | kept: pre-registered n = 10 |
| **Cheap (running next)** | V1 mirror freeze (§25): FA1000, FA2000 × 10, GDN-off × 5 | 25 | about 3.5 h | F = 0 arm reuses §22-A (−10 runs); upper bound at 5 seeds (−5) |
| **Cheap (running next)** | V2 init × data swap (§26), 4 × 4 incl. 4 reruns | 16 | about 2 h | replaces the 5 × 5 grid (−9) |
| **Cheap (running next)** | V3 early prediction | 0 extra | — | uses V2 snapshots instead of 20 fresh seeds (−20) |
| Medium, gated on V1/V2 | V5 two attention layers only | 10 | about 1.5 h | layer 2/6 placements dropped unless needed (−20) |
| Medium, gated | V4 Mamba2 + DeltaNet, one state size first | 20 | about 3 h | second state size only if all-or-nothing outcomes appear (−20) |
| Medium, gated | V3 branching (lock-in step) | about 36 | about 5 h | only if V2 shows the outcome is reproducible |
| Medium, gated | V8 in-context learning task family | 30 + code | about 5 h | — |
| Expensive, last | V6 LM-scale hybrids | 8 | 1–2 GPU-days | 1-seed pilot first |
| Needs approval | V7 public hybrid audit | inference only | a few h | needs model downloads |

**Gates.**
- V4, V5 and V8 start only if V1 supports the race (Q1) or GDN-off shows attention is learnable without a competitor.
- V3 branching needs V2's diagonal reruns to reproduce.
- V6 needs the race to survive the medium tier.

**Design choice that keeps V1 honest.** The attention-frozen runs train for 5000 + F steps, so attention gets the same 5000 trainable steps as the control. Otherwise a drop in recruitment could just reflect less training time.

## 5. Recommended order
1. **V1 and V2 first.** They are cheap, they sharpen the causal claim past what Shen et al. show, and V2 is new.
2. **V3 next.** It produces the practical early-warning tool.
3. **V4 and V5.** These test generality within the synthetic setting.
4. **V8** extends the claim to in-context learning beyond retrieval, if the race survives V1–V3.
5. **Then V6 or V7** for the "beyond synthetic" claim. V7 is cheapest if downloads are acceptable.

**Stop rule:** if V1 falsifies H4 *and* V4 shows no bistability in other mixers, the thesis shrinks to "a GDN-specific seed lottery", and we write up what we have.
