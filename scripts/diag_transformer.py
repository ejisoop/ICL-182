"""Fast transformer ablations on MQAR N=4 (plan §16).  One variant per call:

    python scripts/diag_transformer.py <variant> [steps]

variants: base | fp32 | norope | manualattn | layers2 | conv | gdn (positive reference)
Same model code, data generator, collate and loss as src/training/train.py; batch 64, AdamW lr 1e-3,
wd 0.1, 100-step warmup.  Prints train answer loss and accuracy on 512 fresh N=4 prompts.
"""
from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import replace

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import src.models.common as common  # noqa: E402
from src.data import mqar  # noqa: E402
from src.data.dataset import collate_lm  # noqa: E402
from src.models import ModelConfig, build_model  # noqa: E402

variant = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
torch.manual_seed(0)
dev = torch.device("cuda")
assert torch.cuda.is_available()

if variant == "norope":
    common.apply_rope = lambda x, cos, sin: x
if variant == "manualattn":
    def manual(q, k, v, is_causal=True):
        T = q.shape[-2]
        s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
        return (s.softmax(-1) @ v.float()).to(q.dtype)
    F.scaled_dot_product_attention = manual  # common.py calls F.scaled_dot_product_attention

cfg = ModelConfig(vocab_size=mqar.VOCAB_SIZE, gdn_head_dim=64)
if variant == "layers2":
    cfg = replace(cfg, n_layers=2)
if variant == "conv":
    cfg = replace(cfg, attn_conv_size=4)
arch = "pure" if variant == "gdn" else "transformer"
model = build_model(arch, cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
amp = variant != "fp32"
mcfg = mqar.MQARConfig(n_choices=(4,), n_query=4)
rng = random.Random(0)


def batch(n):
    return collate_lm([mqar.encode(mqar.sample_training_prompt(rng.getrandbits(62), mcfg).text) for _ in range(n)])


@torch.no_grad()
def evaluate():
    model.eval()
    b = batch(512)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        lg = model(b["input_ids"].to(dev))
    lab = b["labels"].to(dev)
    m = lab != -100
    hit = (lg.argmax(-1) == lab) & m
    qi = m.long().cumsum(1) * m          # 1-based query index per supervised position
    by_q = [round((hit & (qi == i)).sum().item() / max(1, (qi == i).sum().item()), 3) for i in range(1, 5)]
    model.train()
    return f"{hit.sum().item() / m.sum().item():.3f} by_query={by_q}"


t0 = time.time()
run = 0.0
for step in range(1, steps + 1):
    b = batch(64)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        lg = model(b["input_ids"].to(dev))
    loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), b["labels"].to(dev).view(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    run += loss.item()
    if step % 250 == 0:
        print(f"[{variant}] step {step} train_loss {run / 250:.3f} val_acc_n4 {evaluate()} "
              f"({time.time() - t0:.0f}s)", flush=True)
        run = 0.0
