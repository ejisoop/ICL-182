# Prior work on MQAR mechanisms and short causal convolutions / token-shift in attention and recurrent models

Scope note: sources marked [verified] were read in this session (arXiv abstract/HTML/PDF). Sources marked [background] are well-known papers cited from prior knowledge with arXiv ids. Their specific contents were NOT re-read this session, so treat those details as lower-confidence.

## Q1. Zoology / Based / H3 / Hyena / DeltaNet: short convs, recall, attention vs recurrent, hybrids

### Takeaway
The Hazy Research line shows that attention beats gated-conv/recurrent models on MQAR and that hybrids close most of the gap. H3's shift SSM was introduced specifically so that a recurrent layer can "remember the previous token" for associative recall. These papers focus on short convs as a fix for *recurrent* or linear mixers. None of the sources read here study adding a short conv to the *softmax attention* layer inside a hybrid.

### Cited Findings
- Zoology (Arora, Eyuboglu, Timalsina, Johnson, Poli, Zou, Rudra, Ré, 2023, "Zoology: Measuring and Improving Recall in Efficient Language Models", arXiv:2312.04927) [verified abstract]:
  - Introduces MQAR.
  - 82% of the perplexity gap between gated-convolution models and attention is explained by in-context recall.
  - A 70M attention model beats a 1.4B gated-convolution model on associative recall.
  - Conv–attention hybrids with input-dependent sparse attention close 97.4% of the gap.
  - Source: [arXiv](https://arxiv.org/abs/2312.04927)
- Based (Arora, Eyuboglu, Zhang, Timalsina, Alberti, Zinsley, Zou, Rudra, Ré, 2024, "Simple linear attention language models balance the recall-throughput tradeoff", arXiv:2402.18668) [verified abstract]:
  - Identifies a tradeoff between state size and recall: H3, Mamba and RWKV "struggle at recall".
  - Based combines linear attention with sliding-window attention.
  - The abstract does not discuss short convs. I could not verify Based's short-conv ablation details this session.
  - Source: [arXiv](https://arxiv.org/abs/2402.18668)
- H3 (Fu, Dao, Saab, Thomas, Rudra, Ré, 2023, "Hungry Hungry Hippos", arXiv:2212.14052) [verified abstract]: existing SSMs "struggle with ... recalling earlier tokens"; H3 is "explicitly designed for these abilities" and "matches attention on the synthetic languages" — [arXiv](https://arxiv.org/abs/2212.14052)
- H3 mechanism [background, not re-read]:
  - A shift SSM is applied to K, and a diagonal SSM to the product of shift(K) and V; the output is multiplied by Q.
  - Because of the shift, the state at the value position stores the outer product of the *previous* token (the key) and the current token (the value).
  - This is the same key-into-value-position fusion as our claim 3, but done in a linear-attention/SSM layer rather than softmax attention.
  - Source: [arXiv](https://arxiv.org/abs/2212.14052)
- DeltaNet (Yang, Wang, Zhang, Shen, Kim, 2024, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length", arXiv:2406.06484) [verified]:
  - Short-conv ablation at 340M/15B tokens: removing the conv hurts every metric shown:
    - Wiki ppl 29.08 vs 28.24 with conv
    - LAMBADA ppl 50.87 vs 37.37
    - FDA 4.5 vs 12.8
    - SWDE 24.6 vs 26.4
  - On MQAR they "do not use convolutions" and DeltaNet still "performs perfectly (even without convolution)".
  - The paper justifies the short conv only as a generalization of the shift SSM. It makes no induction or one-layer claim.
  - Source: [arXiv HTML](https://arxiv.org/html/2406.06484v6)
- Gated DeltaNet (Yang, Kautz, Hatamizadeh, 2024, arXiv:2412.06464): no direct ablation removing GDN's short conv was found in search results — [arXiv](https://arxiv.org/abs/2412.06464)
- Mechanistic evaluation (Aryaman Arora, Rathi, Selvam, Csordás, Jurafsky, Potts, 2025, "Mechanistic evaluation of Transformers and state space models", arXiv:2505.15105) [verified]:
  - Setup: mostly 2-layer models, d ∈ {16,…,256}, vocabulary 8192, 32 KV pairs.
  - Attention and Based use "a 2-layer mechanism which stores key–value associations at the value token" (induction).
  - Mamba uses "direct retrieval, a 1-layer mechanism which writes the association to the query token".
  - "Without short convolution, Mamba fails to learn AR at all." The jump happens from d_conv=1 to 2, "which introduces previous token information and thus enables AR".
  - In most checkpoints the conv moves key information "to the next key" rather than to the value.
  - 1-layer Attention/Based fail AR. 1-layer Mamba reaches 96.25%.
  - H3 and BaseConv fail to learn their AR setup. Hyena and DeltaNet do direct retrieval.
  - Source: [arXiv](https://arxiv.org/html/2505.15105v3)

### Inferences
- The idea that "a short conv or shift supplies the previous-token step of induction" is established for recurrent/linear layers (H3; Arora et al. 2025 for Mamba). Our hybrid result transfers it to the softmax attention layer of a GDN hybrid. Q2–Q3 show this transfer itself has been made before for standalone transformers.

### Gaps
- I did not read the full Zoology or Based papers this session. Their exact statements about BaseConv's short conv and Based's short-conv ablation are unverified here.
- I found no paper that studies whether the attention layer in a GDN (or any recurrent+attention) hybrid gets "recruited" for retrieval, or how a conv on that layer's q/k/v changes recruitment.

## Q2. Allen-Zhu, Physics of LM Part 4.1: Canon layers

### Takeaway
Canon layers are causal kernel-4 depthwise convs with a residual connection. Canon-B sits on q/k/v inside attention. The paper states directly that Canon "lets one attention layer perform associative recall that would otherwise take two", showing this on a simple 500-token copying/recall task. This anticipates the *capability* part of claim 2. It does not anticipate the attention-offset mechanism (claim 3) or the hybrid-recruitment framing.

### Cited Findings
- Citation: Zeyuan Allen-Zhu, 2025, "Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers", arXiv:2512.17351. NeurIPS 2025; v2 adds GDN experiments. Sources: [arXiv](https://arxiv.org/abs/2512.17351), [NeurIPS](https://neurips.cc/virtual/2025/poster/116327)
- Definition: h'_t = h_t + conv1d([h_t, h_{t-1}, h_{t-2}, h_{t-3}]), a trainable causal conv with kernel 4, in residual form. Adding SiLU gave "no measurable benefit", so it is omitted. That differs from our SiLU variant. — [alphaXiv full text](https://www.alphaxiv.org/abs/2512.17351.md)
- Placements — [alphaXiv](https://www.alphaxiv.org/abs/2512.17351.md):
  - Canon-A: before attention, after RMSNorm
  - **Canon-B: inside attention, after the Q/K/V projections**
  - Canon-C: before the MLP
  - Canon-D: inside the MLP
- One-layer recall claims — [alphaXiv](https://www.alphaxiv.org/abs/2512.17351.md):
  - Figure 5 caption: "A trivial token-copying experiment for 500 tokens ... 1-layer RoPE requires d ≥ 128, while 2-layer RoPE or 1-layer RoPE + Canon achieves 100% with d = 16."
  - Section 5.2: "by making multi-token segments legible at shallow layers, it lets one attention layer perform associative recall that would otherwise take two."
  - Section 4 describes the 2-layer mechanism as "the first copies the first [A] into its neighbor [B]" and calls "associative recall 'needs' two layers" a "folklore" (Remark 4.1: "not a strict lower bound").
- What the Figure 5 experiment does not specify:
  - Which Canon sublayer (A or B) was used is not stated. The Canon-A/B/C/D sublayer ablation covers Depo/Brevo/Mano/Lano, not this recall task.
  - The paper does not use MQAR and has no attention-map analysis of which offset gets attended.
  - Source: [alphaXiv](https://www.alphaxiv.org/abs/2512.17351.md)
- Broader results — [alphaXiv](https://www.alphaxiv.org/abs/2512.17351.md):
  - Reasoning depth (multi-hop Depo) rises 2–4× for RoPE.
  - NoPE+Canon matches RoPE+Canon.
  - Canon lifts GLA from 1-hop to 4-hop.
  - Mamba2's built-in conv1d "acts as partial Canon-B"; removing it drops Mamba2 to GLA level.
  - GDN benefits least.
  - The 2–4× depth gain is attributed to learning dynamics, not to saving one layer.
  - Canon mainly speeds learning: "with unlimited training data and steps, vanilla RoPE could eventually reach comparable accuracy".
- The paper credits the causal conv1d to H3's "shift-SSM" — [alphaXiv](https://www.alphaxiv.org/abs/2512.17351.md)

### Inferences
- **FLAG (claim 2):** Canon-B is architecturally almost the same intervention as ours: a kernel-4 causal conv on q/k/v. The paper explicitly states the one-layer recall consequence. Our novelty must therefore rest on:
  - the hybrid setting: the GDN hybrid's attention layer is otherwise not recruited
  - MQAR at up to 256 pairs
  - the attention-offset mechanism and the size-2 prediction
  - the elimination shortcut
- The finding that Canon "mainly speeds learning" fits our observation that the plain 8-layer transformer failed to learn recall within budget.

### Gaps
- I read only the first ~100k characters of the full text, so later sections (6–8, appendices) may contain more mechanistic material.
- Part 4.2 ("Canon Layers at Scale...") was not read.

## Q3. Primer, RWKV, Mamba conv1d, CAT, and "short conv lets one attention layer solve AR"

### Takeaway
Two papers directly show that a short conv on attention's q/k/v lets a *single* softmax attention layer solve MQAR:
- CAT (Li et al. 2024), with a proof whose construction attends to the position after the key
- Okpekpe & Orvieto (2025), empirically: conv on K or V alone suffices, conv on Q alone fails

Together with Canon, these anticipate claim 2, and partly claim 3, for standalone attention.

### Cited Findings
- **CAT** (Mingchen Li, Xuechen Zhang, Yixiao Huang, Samet Oymak, 2024, "On the Power of Convolution Augmented Transformer", arXiv:2407.05591; arXiv preprint) [verified]:
  - CAT "incorporates convolutional filters in the K/Q/V embeddings of an attention layer" and "can provably solve the associative recall (AR) and copying tasks using a single layer".
  - **Theorem 1, key-delay construction:** the conv shifts keys forward, so the key at position α+1 (right after the earlier occurrence of the query token) encodes that token. The query attends there and reads value x_{α+1}. This is attention to offset +1, the value token, which is exactly our conv-size-2 prediction.
  - **Theorem 1, value-delay construction:** F_v = D_{-1}, W_v = 2I.
  - Theorem 2 covers length generalization.
  - MQAR experiments: width-3 filter, 1-layer CAT, d ∈ {32,64,128}, sequence length 64–512, 16–128 keys. "the single-layer CAT model maintains 100% accuracy across all experimental settings." The 2-layer Based/Mamba/attention baselines do worse.
  - The paper notes that K/Q convs gave no noticeable benefit on real data.
  - Source: [arXiv HTML](https://arxiv.org/html/2407.05591)
- **Okpekpe & Orvieto** (Destiny Okpekpe, Antonio Orvieto, 2025, "Revisiting associative recall in modern recurrent models", arXiv:2508.19029; v1 titled "When recalling in-context, Transformers are not SSMs") [verified PDF]:
  - Quote: "We incorporate a 1D convolution before the Query, Key and Value matrix projections ... enabling the model to solve MQAR with just one layer ... applying the convolution to either the Key or Value matrix alone is sufficient".
  - Table 3 (1-layer MQAR accuracy):

    | Model | Accuracy |
    |---|---|
    | Attention | 2% |
    | Attention + conv on QKV | 99% |
    | Attention + conv on K | 99% |
    | Attention + conv on V | 99% |
    | Attention + conv on Q | 2% |
    | Mamba | 99% |
    | Mamba without conv1d | ~98% |

  - They follow Li et al. 2024.
  - 1-layer transformers show an induction-like loss drop but stay at chance.
  - 2-layer attention always solves MQAR and is robust to learning rate. SSMs are learning-rate-brittle.
  - Sources: [arXiv](https://arxiv.org/abs/2508.19029), [PDF](https://arxiv.org/pdf/2508.19029v2)
- **Conflict between sources:**
  - Okpekpe & Orvieto: Mamba without conv1d stays at ~98% on 1-layer MQAR.
  - Arora et al. 2025: "Without short convolution, Mamba fails to learn AR at all."
  - The setups differ: learning-rate tuning, task format, and 1 vs 2 layers. Sources: [Okpekpe & Orvieto](https://arxiv.org/pdf/2508.19029v2); [Arora et al.](https://arxiv.org/html/2505.15105v3)
- [background, not re-read this session]:
  - Primer (So, Mańke, Liu, Dai, Shazeer, Le, 2021, "Primer: Searching for Efficient Transformers for Language Modeling", arXiv:2109.08668): adds a 3×1 depthwise conv after each Q/K/V projection ("Multi-DConv-Head Attention") and squared ReLU. Motivated by LM efficiency, not recall analysis. [arXiv](https://arxiv.org/abs/2109.08668)
  - RWKV (Peng et al., 2023, arXiv:2305.13048) uses token shift, a learned interpolation of x_t and x_{t-1} before the r/k/v projections. [arXiv](https://arxiv.org/abs/2305.13048)
  - Mamba (Gu & Dao, 2023, arXiv:2312.00752) uses a causal depthwise conv1d of size 4 before the SSM. [arXiv](https://arxiv.org/abs/2312.00752)
  - Hyena (Poli et al., 2023, arXiv:2302.10866) uses short explicit convs on projections plus long implicit convs. [arXiv](https://arxiv.org/abs/2302.10866)

### Inferences
- **FLAG (claim 2):**
  - CAT and Okpekpe & Orvieto already show that a short conv on q/k/v enables 1-layer softmax-attention MQAR at 100%/99%.
  - Canon-B shows the same intervention in a general architecture paper.
  - What remains new is *recruitment within a GDN hybrid*: an 8-layer hybrid where the attention layer would otherwise stay unused for retrieval. Also new is 100% up to 256 pairs at d=256.
- **FLAG (claim 3, partial):**
  - CAT's key-delay construction is exactly "attend to the position after the key, whose key embedding contains the queried key, and read the value there". For kernel size 2 this predicts offset +1, matching our size-2 result.
  - What I found no prior source for:
    - the empirical observation that learned size-4 heads concentrate 81–98% of their attention on offsets +2/+3, with value read from a fused window
    - a pre-registered kernel-size→offset prediction
  - Arora et al. 2025 report empirically that Mamba's conv moves the key into the *next* position. That is related but concerns an SSM, not attention.
- Okpekpe & Orvieto's "conv on V alone suffices" suggests a second solution in which attention targets the key position while V carries next-token information. With a causal conv that seems to need a different alignment, so the mechanism there is not explained. That is an inference; the paper gives no attention-map analysis.

### Gaps
- I found no paper reporting learned attention-offset histograms (+1/+2/+3) for conv-augmented attention on MQAR.
- I could not read the full CAT text past ~100k characters. Exact kernel-size ablations in its MQAR experiments are unverified.

## Q4. Theory/mechanistic: induction needs two layers; one-layer induction via shift/conv

### Takeaway
Classic induction heads are 2-layer circuits: a previous-token head followed by an induction head. Folklore, plus some lower-bound results, say one-layer softmax attention cannot do AR cheaply. Shift/conv supplies the previous-token step locally, and this is formalized by CAT and stated by Canon.

### Cited Findings
- [verified] Okpekpe & Orvieto: 1-layer transformers stay at chance on MQAR. They attribute this to memory size and note that "1-layer Transformer also exhibits a loss drop reminiscent of induction head formation". — [arXiv](https://arxiv.org/pdf/2508.19029v2)
- [verified] Arora et al. 2025: Attention and Based implement AR as 2-layer induction, storing the association at the value token. — [arXiv](https://arxiv.org/html/2505.15105v3)
- [verified] Allen-Zhu: "associative recall 'needs' two layers" is folklore, "not a strict lower bound"; Canon removes one layer. — [alphaXiv](https://www.alphaxiv.org/abs/2512.17351.md)
- [background, not re-read]:
  - Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits": induction heads need K-composition with a previous-token head in an earlier layer, so attention-only models need at least 2 layers. [transformer-circuits](https://transformer-circuits.pub/2021/framework/index.html)
  - Olsson et al. 2022, "In-context Learning and Induction Heads", arXiv:2209.11895. Notably, they report that a "smeared key" architecture (keys mixed with the previous token's key via a learned interpolation) lets *one-layer* models form induction heads, and induction heads form earlier. This is a direct conceptual precursor of conv-on-K. [arXiv](https://arxiv.org/abs/2209.11895)
  - Bietti et al. 2023, "Birth of a Transformer: A Memory Viewpoint", arXiv:2306.00802: two-layer induction mechanism via associative memories. [arXiv](https://arxiv.org/abs/2306.00802)
  - Sanford, Hsu, Telgarsky 2023, "Representational Strengths and Limitations of Transformers", arXiv:2306.02896: lower bounds for one-layer attention. [arXiv](https://arxiv.org/abs/2306.02896)

### Inferences
- **FLAG (claim 3):** Olsson et al.'s smeared-key experiment (if recalled correctly), CAT's key-delay theorem, and H3's shift-K together form a strong prior-art chain for "local shift in K turns attention into one-hop recall at the post-key position". Our contribution is the empirical offset signature under a size-4 conv on all of q/k/v and the predicted shift to +1 at size 2.

### Gaps
- I did not re-verify the smeared-key text from Olsson et al. this session. Check its exact wording before citing.
- Reddy 2023 and "What makes induction heads" papers were not checked.

## Q5. Known failures and shortcuts of plain transformers on MQAR

### Takeaway
Documented failures are: 1-layer attention failing MQAR, transformers needing 2 layers, and slower learning without local mixing. **I found no prior report of an "elimination" shortcut** (per-query accuracy 1/4, 1/3, 1/2, 1 when N=4 queries over the same pairs).

### Cited Findings
- 1-layer attention: 2% on MQAR; it does not benefit from width — [Okpekpe & Orvieto](https://arxiv.org/pdf/2508.19029v2)
- Canon's benefit is mostly learning speed. Vanilla RoPE might eventually catch up "with unlimited training data and steps" — [Allen-Zhu](https://www.alphaxiv.org/abs/2512.17351.md)
- A targeted search ("process of elimination", "previously queried keys") returned no source describing an elimination strategy in AR/MQAR. The nearest hit is Daniels et al. 2025 (arXiv:2507.01414, "Decomposing Prediction Mechanisms for In-Context Recall"), which describes symbolic-label vs Bayesian-style recall mechanisms, not elimination — [search result / arXiv](https://arxiv.org/abs/2507.01414)

### Inferences
- An elimination shortcut is only possible when queries in a prompt draw keys *without replacement* from the same N pairs and earlier answers are visible. It is therefore a property of the MQAR data format as well as the model. Prior MQAR implementations (Zoology) use many queries per sequence, so the shortcut could plausibly appear elsewhere unreported.
- On present evidence, the elimination shortcut appears novel as a reported finding. Confidence is moderate: absence of evidence from a limited search.

### Gaps
- I did not inspect Zoology's MQAR generator to check whether query keys are sampled without replacement. That determines whether the elimination shortcut is available in standard MQAR.
- No paper found reports per-query-index accuracy breakdowns on MQAR.
