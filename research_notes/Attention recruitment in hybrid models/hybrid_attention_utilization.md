# Attention utilization in hybrid recurrent/SSM–attention LMs: which attention layers matter, and do they get used?

Scope note: Items marked [verified] were checked against the paper's arXiv page or HTML during this session (via fetch or search summaries). Items marked [from prior knowledge, not re-fetched] come from my training knowledge of well-known papers. They are cited with arXiv IDs, but their numbers should be spot-checked before going into a paper. Our claims: (1) in an 8-layer d=256 GDN hybrid with one middle softmax layer trained on MQAR, the attention layer is often never recruited (zeroing it changes accuracy by ≤6 pp). (4) Larger GDN key dim (8→16→32→64) suppresses recruitment (4/10, 0/10, 0/10, 0/10 seeds).

## Q1. Production hybrid papers: do they ablate or analyze attention layers, and what did they find?

### Takeaway
Most production hybrid reports (Jamba, Zamba, Samba, Griffin, Nemotron-H, MiniMax-01, Qwen3-Next, Kimi Linear, Falcon-H1, GDN) justify a small attention fraction by citing retrieval and in-context learning gains. They do not run per-layer attention ablations. The real ablation evidence comes from follow-up interpretability papers on pretrained hybrids. Those papers consistently find attention necessary for exact retrieval at scale, with no recurrent compensation. That is the opposite regime from our dormant-attention finding.

### Cited Findings
- **Bick, Xing, Gu (ICML 2025), "Understanding the Skill Gap in Recurrent Language Models: The Role of the Gather-and-Aggregate Mechanism," arXiv:2504.18574** [verified].
  - Both Transformers and SSMs implement retrieval with Gather-and-Aggregate (G&A) heads, and the Transformer–SSM gap sits in a few heads.
  - Pretrained hybrids "delegate the role of Aggregate Heads to attention." In Section 5.3 this is stated as a hypothesis.
  - Zamba2-7B (6:1 Mamba2:attention, two shared attention blocks): disabling 9 attention heads (L47 and L59) drops MMLU from 64.3% to 34.9%, while knowledge tasks stay around 70%. Zamba2-2.7B goes from 55.7 to 42.4 MMLU with 10 heads removed and to 37.2 with 20.
  - In Llamba-8B (pure distilled SSM), swapping one Llama attention layer (L17) back in raises MMLU from 33% to 50%. A single head (L17H24) gets it to 44%.
  - Sources: [arXiv HTML v2](https://arxiv.org/html/2504.18574v2), [PMLR](https://proceedings.mlr.press/v267/bick25a.html).
- **Michalak & Abreu (2025), "Some Attention is All You Need for Retrieval," arXiv:2510.19861 (mech-interp workshop)** [verified].
  - Models: RecurrentGemma-2B/9B and Jamba-Mini-1.6. Method: entropy-based top-k head sparsification.
  - Full attention ablation (k=0) gives 0% retrieval in every model, and "SSM layers show no compensatory mechanisms even with improved prompting" (Just-Read-Twice prompting).
  - About 15% of heads (k=5 of 32 in Jamba) keep near-perfect retrieval.
  - Fully ablating attention in Jamba costs about 42 pts MMLU but only 6.6–9.1 pts GLUE.
  - Key quote: "retrieval depends exclusively on self-attention layers."
  - Sources: [arXiv](https://arxiv.org/html/2510.19861v1), [OpenReview](https://openreview.net/pdf?id=SAYCGeL5aQ).
- **Afendulev, Dontsov, Tutubalina, Korznikov (Sep 2026), "What Attention Recalls and Recurrence Controls in Hybrid Language Models," arXiv:2609.04434** [verified].
  - Models: Qwen3.5-4B/9B/27B (GDN) and Falcon-H1-3B/7B/34B. Method: split-prefill, keeping only the KV cache or only the recurrent state.
  - KV-retrieve under rec-only is 0/600 on every seed and model. Under KV-only it is 0.64–0.99.
  - Language-following survives under rec-only (0.70 for Qwen3.5-4B) but collapses under KV-only (0.01).
  - On Qwen3.5-4B, keeping KV only for the lower half of attention layers drops KV retrieval to 0.02. This means the upper attention layers do the retrieval.
  - Recurrent state size is not ablated.
  - Source: [arXiv](https://arxiv.org/html/2609.04434v1).
- **Kale, Baser, Vishwanath (Sep 2026), "The Key Handoff: Retrieval in Hybrid Language Models," arXiv:2609.32942** [verified].
  - Models: 12 pretrained checkpoints, including Nemotron-H-8B/47B, Granite-4.0-H, Nemotron Nano, and Falcon-H1, on synthetic binding tasks.
  - "An attention layer converts the key in every model we tested." In Nemotron-H-8B, attention carries 95% of the key's rise while being only 4 of 28 token-mixing layers.
  - However, recurrent layers *after* the last attention layer can themselves retrieve a binding from their state in 4 of 7 hybrids. Swapping the memory raised the odds of the new answer 2.7× in Nemotron-H. Nemotron-H-47B and Nano-12B-v2 show no such read.
  - Skipping the last attention layer's update *increases* the recurrent memory-read advantage: +22 pts in Nemotron-H, +11 in Granite-Small, +4.4 in Nano-9B-v2, +1.4 in Nano. This is suggestive evidence of overlap or competition between the two paths.
  - On a word task, attention's share falls to 0.86.
  - Authors: "which hybrids do this is not settled by their architecture or training." They also call cross-model comparisons observational.
  - Models had to pass a 60% accuracy gate. No seed study and no state-size study.
  - Source: [arXiv](https://arxiv.org/html/2609.32942).
- **Zeng, Feng, Chen (Nov 2026), "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models," arXiv:2611.01909** [verified, abstract only].
  - In Qwen3.5 (GDN) and Granite-4.0 (Mamba-2), linear-attention layers build the retrieval query (an "Encode–Address" circuit), and softmax attention performs the lookup.
  - Transplanting the Address representation redirects retrieval in 0.97–0.99 of cases.
  - Source: [arXiv](https://arxiv.org/abs/2611.01909).
- **Borobia, Seguí-Mas, Tormo-Carbó (Mar 2026), "Functional Component Ablation Reveals Specialization Patterns in Hybrid Language Model Architectures," arXiv:2603.22473** [verified].
  - Models: Qwen3.5-0.8B (GDN + softmax) and Falcon-H1-0.5B, with zero-output ablations.
  - Removing attention in Falcon-H1 drops MMLU from .568 to .228 and ARC-C from .736 to .214, but perplexity only rises about 3.2×. Removing the SSM raises perplexity about 53×.
  - Conclusion: the SSM is the LM backbone and attention is complementary. Early-layer ablations hurt more than late ones.
  - Hybrids are "20–119×" less sensitive than a Transformer to random layer removal.
  - Source: [arXiv](https://arxiv.org/html/2603.22473v1).
- **Bae et al. (Meta FAIR/KAIST, 2025–26), "Hybrid Architectures for Language Models: Systematic Analysis and Design Insights," arXiv:2510.04800** [verified].
  - Studies the ratio and placement of attention blocks, not per-layer ablation.
  - At 1B scale, a 1:5 Transformer:Mamba ratio gets DCLM NLL 2.735, versus 2.750 for pure Transformer.
  - "Never place Transformer blocks at the front," because early attention is nearly uniform. Middle placement is preferred, and a learned mixing weight favors Transformer in middle layers.
  - No state-size ablation in the visible text.
  - Source: [arXiv](https://arxiv.org/html/2510.04800v3).
- **Hymba (Dong et al., ICLR 2025), arXiv:2411.13676** [verified via search summary].
  - Per-layer importance is measured by zeroing the attention or SSM branch (β1/β2 = 0) and recording Hellaswag accuracy (Fig. 3, plus Fig. 13 for more tasks). Relative importance is input- and task-adaptive.
  - 300M ablation: Mamba-only scores 19.23 on recall versus 39.98 for the Transformer.
  - I did not retrieve the per-layer values.
  - Source: [arXiv](https://arxiv.org/html/2411.13676v1).
- **Jamba (Lieber et al. 2024), arXiv:2403.19887** [from prior knowledge, not re-fetched].
  - Uses a 1:7 attention:Mamba ratio. Pure Mamba fails in-context format following (IMDB, QuAC, NarrativeQA), and the hybrid fixes it.
  - The paper shows induction-like heads in the hybrid's attention layer and attributes ICL to them. No per-layer ablation.
  - Source: [arXiv](https://arxiv.org/abs/2403.19887).
- **Waleffe et al. (2024), "An Empirical Study of Mamba-based Language Models," arXiv:2406.07887** [from prior knowledge, not re-fetched].
  - 8B Mamba-2-Hybrid: 24 Mamba-2, 4 attention, and 28 MLP layers (about 7% attention). Pure Mamba/Mamba-2 lag on 5-shot MMLU and Phonebook copying, and the hybrid closes or exceeds the gap.
  - Attention layers are spread evenly. To my knowledge it compares architectures (0 vs ~7% attention) rather than ablating individual attention layers in a trained hybrid.
  - Source: [arXiv](https://arxiv.org/abs/2406.07887).
- **Other reports** [from prior knowledge, not re-fetched]. These motivate attention by retrieval benchmarks and do not report per-layer attention ablations, as far as I know:
  - MiniMax-01 (arXiv:2501.08313): 1 softmax per 7 lightning-attention layers; pure linear underperforms on retrieval/NIAH.
  - Gated DeltaNet (Yang, Kautz, Hatamizadeh, arXiv:2412.06464): H1 = GDN + SWA, H2 = Mamba2 + GDN + SWA.
  - Samba (arXiv:2406.07522): Mamba + SWA.
  - Griffin (arXiv:2402.19427): RG-LRU + local attention.
  - Nemotron-H (arXiv:2504.03624): about 8% attention layers.
  - Qwen3-Next: 3:1 GDN:gated attention.
  - Kimi Linear (arXiv:2510.26692): 3:1 KDA:MLA.
  - Falcon-H1 (arXiv:2507.22448): parallel attention + Mamba-2 heads.

### Inferences
- At pretrained scale, the literature consistently finds that attention in hybrids is *recruited and necessary* for exact retrieval, and recurrence does not compensate (Michalak & Abreu; Afendulev et al.; Bick et al.). Our claim 1 (dormant attention on MQAR in small models) is not anticipated by these papers. It contrasts with them, which makes it novel but in need of careful framing: small-scale synthetic training versus web-scale pretraining.
- The Key Handoff paper is the closest to our framing. It shows that recurrent memory can do some retrieval in some hybrids, that this varies across models in ways "not settled by architecture or training," and that removing the last attention layer's update strengthens the recurrent read. That is partial, observational evidence for a recurrent/attention overlap, but it does not show dormant attention.

### Gaps
- I found no production tech report that ablates individual attention layers of the final released hybrid and reports which ones are unused.
- I did not retrieve Hymba's per-layer Fig. 3 numbers.
- Waleffe et al. may contain placement or ablation tables I did not re-check.

## Q2. Jet-Nemotron / PostNAS: how few attention layers matter, and how was it measured?

### Takeaway
PostNAS (Gu et al., NVIDIA, arXiv:2508.15884, Aug 2025) finds that only 2–3 full-attention layers in Qwen2.5-1.5B are critical for retrieval and about 2 for MMLU, and that the two sets differ. Importance is measured with a once-for-all supernet and per-layer task scores, not by zeroing layers in a trained hybrid.

### Cited Findings
- **Method:** Start from pretrained Qwen2.5 with frozen MLPs. Build a once-for-all supernet by adding a linear-attention path alongside each layer, sampling one active path per training step, and training with feature distillation. Then beam-search full-attention placements under a budget (e.g., 2 layers). — [arXiv HTML](https://arxiv.org/html/2508.15884v3)
- **Search objective:** lowest loss on the correct answer for MMLU, and accuracy for math and retrieval. For the per-layer heatmap (Fig. 5a), each layer is set to full attention in turn with all others linear. — [arXiv HTML](https://arxiv.org/html/2508.15884v3)
- **Findings:**
  - "Not all attention layers contribute equally."
  - About two layers are critical for MMLU, and "just two to three layers are particularly crucial" for retrieval.
  - "Layers that are critical for MMLU accuracy are not necessarily important for retrieval tasks."
  - For math, the union of the MMLU and retrieval layers covers most of what is needed.
  - Searched placement "significantly outperforms uniform placement."
  - Source: [arXiv HTML](https://arxiv.org/html/2508.15884v3)
- **Final architecture:**
  - Jet-Nemotron-2B (28 blocks): full attention at layers 15 and 20 (retrieval-guided), SWA at 21 and 22 (MMLU-guided), JetBlock elsewhere.
  - Jet-Nemotron-4B: the text and Table 9 disagree (text says 3 full-attention layers, 18/21/33; Table 9 says 5).
  - Up to 53.6× generation throughput.
  - Sources: [arXiv HTML](https://arxiv.org/html/2508.15884v3), [abs](https://arxiv.org/abs/2508.15884)

### Inferences
- PostNAS asks which single layer, when given attention, helps most, measured in a distilled supernet. That is different from our question of whether a trained hybrid's attention layer is used. It shows that attention in a non-critical position adds little, which is a weak cousin of our "dormant" claim. It says nothing about seeds or recurrent strength.

### Gaps
- No exact heatmap numbers are given in the text.

## Q3. Distillation/conversion into hybrids: criteria for which attention to keep, and evidence that most is unneeded

### Takeaway
Conversion work shows that only a small, specific subset of attention layers or heads needs to stay softmax. Bick et al. (2026) also report that once retrieval heads are kept, the SSM state can be shrunk 8×, and that large recurrent states otherwise compensate for missing retrieval. This trade-off between attention and recurrent state capacity is the nearest published statement to our claim 4, but it runs in the converse direction and comes from distillation, not from-scratch training.

### Cited Findings
- **Bick, Xing, Gu (Feb 2026), "Retrieval-Aware Distillation for Transformer-SSM Hybrids," arXiv:2602.11374** [verified, abstract].
  - Heads are ablated on a synthetic retrieval task, and only the G&A heads are kept.
  - About 2% of attention heads (10 heads in a 1B model) recover over 95% of teacher performance on retrieval-heavy tasks. Hybrids keeping ≥25% of heads uniformly need far more.
  - "Large recurrent states often compensate for missing retrieval," and with retrieval heads kept the SSM state dimension can be cut 8×, making the model 5–6× more memory-efficient.
  - Individual-component ablation shows only 5/492 SSM heads matter for retrieval, i.e. retrieval is offloaded to attention.
  - Sources: [arXiv](https://arxiv.org/abs/2602.11374), [ResearchGate](https://www.researchgate.net/publication/400741506_Retrieval-Aware_Distillation_for_Transformer-SSM_Hybrids)
- **Li, Yang, Tan, Mishra, Panda, Zhou, Kim (Dec 2025; ICLR 2026), "Distilling to Hybrid Attention Models via KL-Guided Layer Selection," arXiv:2512.20569** [verified, abstract plus search snippet].
  - Each layer is scored by restoring only that layer to softmax in an all-linear student, briefly distilling, and measuring the gain in teacher–student KL. The top-K layers are kept, and the model is then distilled with RADLADS.
  - Beats uniform interleaving and methods that rely on diagnostic datasets.
  - Sources: [arXiv](https://arxiv.org/abs/2512.20569), [ICLR](https://iclr.cc/virtual/2026/poster/10009449)
- **RAD: Redundancy-Aware Distillation for Hybrid Models via Self-Speculative Decoding (PKSHA, 2025), arXiv:2505.22135** [verified via search snippet].
  - Uses self-speculative decoding to flag redundant attention layers and replaces them with Mamba/Mamba2 blocks.
  - Reports a "Born-Again" effect, with the student beating the teacher on math and code.
  - Source: [arXiv](https://arxiv.org/html/2505.22135v1)
- **HALO, "Hybrid Linear Attention Done Right" (arXiv:2601.22156)** [verified via search snippet].
  - Fixes attention at k = ⌊L/4⌋ layers.
  - States that RNN layers mainly model short-range dependencies and attention models long-range ones.
  - Source: [arXiv](https://arxiv.org/html/2601.22156v1)
- **Other conversion work.** These works use fixed ratios or no kept attention, without per-layer importance criteria:
  - "Morphing into Hybrid Attention Models" (arXiv:2606.30562) notes that converting critical layers degrades performance. [search snippet] — [arXiv](https://arxiv.org/pdf/2606.30562)
  - [from prior knowledge, not re-fetched] Mamba in the Llama (Wang et al. 2024, arXiv:2408.15237) keeps 50%, 25%, or 12.5% attention at regular intervals, and quality degrades as attention shrinks.
  - [from prior knowledge, not re-fetched] LoLCATs (arXiv:2410.10254), MOHAWK (arXiv:2408.10189), and Llamba (arXiv:2502.14458) convert all layers.

### Inferences
- Across conversion work, the consensus is that a few specific attention layers or heads carry retrieval and the rest are replaceable. This is "redundancy" of most attention, not dormancy of the only attention layer.
- The RAD-2026 statement that large recurrent states compensate for missing retrieval is the closest prior statement to our claim 4. It implies attention and recurrent capacity are substitutes for retrieval. It does not show that a stronger recurrent path causes a from-scratch hybrid to *fail to recruit* an available attention layer.

### Gaps
- I did not read the full RAD-2026 paper to see whether it shows state size versus attention reliance as a curve.

## Q4. Attention redundancy in pure Transformers and retrieval heads, and extensions to hybrids

### Takeaway
In pure Transformers, many (especially deep) attention layers are redundant, and retrieval rests on fewer than 5% of heads. Extensions to hybrids (G&A heads, the head-sparsity papers) carry the sparsity result over to hybrids. I found no work applying Attention Drop to hybrids.

### Cited Findings
- **He, Sun, Shen, Li (2024), "What Matters in Transformers? Not All Attention is Needed," arXiv:2406.15786** [verified via search].
  - Attention Drop removes attention layers with high input/output similarity. Removing 50% of attention layers in Llama-2-70B costs about 2.4% performance and gives up to a 48.4% speedup.
  - [from prior knowledge] Deeper attention layers are the most redundant.
  - Source: [arXiv](https://arxiv.org/html/2406.15786v6)
- **Wu et al. (2024), "Retrieval Head Mechanistically Explains Long-Context Factuality," arXiv:2404.15574** [from prior knowledge, not re-fetched].
  - Fewer than 5% of heads are "retrieval heads." They are universal, sparse, and intrinsic (present after continued pretraining).
  - Masking them breaks NIAH and causes hallucination, while masking random heads does not.
  - Source: [arXiv](https://arxiv.org/abs/2404.15574)
- **Hybrid extensions:**
  - Michalak & Abreu: 15% of heads suffice for retrieval in Jamba. — [arXiv](https://arxiv.org/html/2510.19861v1)
  - Bick et al.: 2% of heads in distilled hybrids. — [arXiv](https://arxiv.org/abs/2602.11374)
- **Layer-removal robustness:** a hybrid (Falcon-H1-0.5B) is 20–119× less sensitive to random layer removal than a Transformer. — [arXiv](https://arxiv.org/html/2603.22473v1)

### Inferences
- The redundancy literature concerns many attention layers where few are needed. Our setting has a single attention layer that is sometimes not needed at all. Neither line of work anticipates seed-dependent non-recruitment.

### Gaps
- No Attention-Drop-style study on Jamba, Zamba, or Qwen3-Next was found.

## Q5. Is hybrid attention reported as "lazy"/dormant, or the recurrent part as competing with it? Is seed dependence reported?

### Takeaway
I found **no paper that reports dormant or unrecruited attention in a hybrid, and none that reports seed-dependence of whether a hybrid uses its attention layer.** The pretrained-hybrid literature reports the opposite: attention is always the retrieval locus. The nearest hints at competition are the Key Handoff paper (recurrent layers retrieve after the last attention layer in some models, and removing attention's update strengthens that read) and RAD-2026 (large states compensate for missing retrieval heads).

### Cited Findings
- "An attention layer converts the key in every model we tested"; recurrent memory reads exist in 4/7 hybrids; "which hybrids do this is not settled by their architecture or training." — [Kale et al. 2026, arXiv:2609.32942](https://arxiv.org/html/2609.32942)
- "SSM layers show no compensatory mechanisms." — [Michalak & Abreu 2025](https://arxiv.org/html/2510.19861v1)
- Rec-only retrieval is 0/600 on every seed. Here "seeds" means evaluation seeds, not training seeds. — [Afendulev et al. 2026](https://arxiv.org/html/2609.04434v1)
- "When trained from scratch, hybrid models naturally delegate Aggregate Head functionality to attention layers." This is a hypothesis/claim based on pretrained Zamba2. — [Bick et al. 2025](https://arxiv.org/html/2504.18574v2)
- Pretrained hybrids lose long-range recall after CoT-SFT ("attention amnesia"; HypeNet-9B NIAH-S2@256K falls from 67.2% to 9.4%), which the authors attribute to disrupted W_Q/W_K routing and fix by restoring them (QK-Restore). This shows attention's retrieval role can be lost through fine-tuning. It is not dormancy from initialization, and the paper does not claim recurrent substitution. — [Zhou et al. 2026, arXiv:2606.11052 (EMNLP 2026)](https://arxiv.org/abs/2606.11052)
- A bachelor's thesis (Univ. Groningen) on retrieval in hybrid SSM-Transformers also finds total retrieval failure under full attention ablation, and suggests attention could be reduced substantially. — [thesis PDF](https://fse.studenttheses.ub.rug.nl/36904/1/Thesispaper.pdf)

### Inferences
- **Claim 1 (dormant attention): not anticipated** by anything I found. The closest contrary statement is Bick et al.'s assertion that from-scratch hybrids "naturally delegate" aggregation to attention. Our result is a direct counterexample in the small-model/MQAR regime and is worth framing explicitly against that statement.
- The "lazy/shortcut" framing more broadly (networks preferring an easier available path) is a general deep-learning theme. I found no hybrid-specific citation for it.

### Gaps
- Search coverage of "dormant/lazy/unused attention in hybrid" phrasing was limited to a few queries. A paper using different terminology (e.g. "attention collapse," "redundant softmax layer," "gradient starvation in hybrids") could have been missed.
- I found no study varying training seeds in hybrids and reporting whether attention gets recruited.

## Q6. Does anyone vary recurrent state size and observe reliance on attention changing?

### Takeaway
Not directly, as far as I found. Related evidence exists only in the converse direction (RAD-2026: once attention handles retrieval, the SSM state can shrink 8×; large states compensate for missing retrieval heads) and in pure-recurrent recall scaling with state size. **Claim 4 (larger GDN key dim suppresses attention recruitment across seeds) appears novel.** RAD-2026 is the most important paper to cite and differentiate.

### Cited Findings
- "Large recurrent states often compensate for missing retrieval"; SSM state can be reduced 8× once retrieval heads are kept. — [Bick, Xing, Gu 2026, arXiv:2602.11374](https://arxiv.org/abs/2602.11374)
- Pure-recurrent models: MQAR recall scales primarily with recurrent state size, roughly S/32 associations at vocab 8192. — ["Eliciting the Recall Capacity of Linear Attention," arXiv:2611.32969](https://arxiv.org/html/2611.32969)
- Recall–state-size trade-off across architectures (Based). — [Arora et al. 2024, arXiv:2402.18668](https://arxiv.org/pdf/2402.18668)
- Afendulev et al. claim KV-only retrieval improves with model size. This holds for Qwen (0.89→0.94→0.99) but not for Falcon (0.64→0.99→0.85). There is no state-size ablation. — [arXiv:2609.04434](https://arxiv.org/html/2609.04434v1)
- Bae et al. (Meta) report no state-size ablation in the visible text. — [arXiv:2510.04800](https://arxiv.org/html/2510.04800v3)
- DART (arXiv:2608.02032) runs MQAR ablations of an attention branch over Mamba-2 states (N=16). It is not a standard hybrid, and I did not verify any state-size-versus-attention-reliance result. — [arXiv](https://arxiv.org/pdf/2608.02032)

### Inferences
- RAD-2026's distillation result (fixed attention heads, shrinking state) and our from-scratch result (growing state, attention stops being recruited) are two sides of the same substitution between attention and recurrent capacity. We should cite RAD-2026 as anticipating the *capacity-substitution* idea. It does not anticipate the *training-dynamics/recruitment* claim: that a stronger recurrent path prevents the attention layer from ever learning to retrieve.

### Gaps
- I did not read the full text of RAD-2026 or the Eliciting-Recall paper for hybrid-specific state-size sweeps.
- I did not check MAD (Poli et al. 2024, arXiv:2403.17844) or Zoology (Arora et al. 2023, arXiv:2312.04927) for hybrid MQAR sweeps over state size. They are plausible places for related small-scale hybrid results and should be checked.
