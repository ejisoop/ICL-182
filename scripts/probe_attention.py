"""Exploratory mechanism probe (plan §21): what does a hybrid's single attention layer do on MQAR?

    python scripts/probe_attention.py --runs checkpoints/mqar_conf_k8/*_s* --out results/probe_k8.csv

For each run and N in {32, 128, 256}, on 256 fresh prompts (seed 999, disjoint from training seeds by construction
of the stream; not the test set):
  acc            query accuracy, unmodified model
  acc_attn_off   accuracy with the attention layer's output zeroed (hybrids only)
  acc_gdn4_off   accuracy with layer 4's mixer zeroed in the pure model (matched-depth control)
  per head h:    mean attention weight from each '->' position to the bound value token (val_mass_h),
                 to the bound key token (key_mass_h), and the fraction of queries whose top-1 attended
                 position is the bound value (val_top1_h).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, ".")
from src.data import mqar  # noqa: E402
from src.models import build_model  # noqa: E402
from src.models.common import apply_rope, rope_cache  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.training.train import model_config_from  # noqa: E402

ARROW = mqar.TOK2ID["->"]


LOADS = {"recall": (32, 128, 256), "class": (16, 32, 64), "shift": (4, 8, 32)}   # §34: probe loads per variant


def prompts(n, count, seed=999, variant="recall"):
    rng = random.Random(seed * 1000 + n)
    ps = [mqar.MAKERS[variant](rng, n, 8) for _ in range(count)]
    ids = torch.tensor([mqar.encode(p.text) for p in ps])
    return ids, torch.tensor([p.ranks for p in ps])


def zero_mixer(block):
    return block.mixer.register_forward_hook(lambda m, i, o: torch.zeros_like(o) if torch.is_tensor(o)
                                             else (torch.zeros_like(o[0]),) + tuple(o[1:]))


@torch.no_grad()
def run_one(run: Path, dev):
    meta = json.loads((run / "metadata.json").read_text())
    model = build_model(meta["arch"], model_config_from(meta["config"])).to(dev).eval()
    load_checkpoint(run / "final.pt", model, restore_rng=False, map_location=dev)
    attn = model.attention_layer_indices()
    rows = []
    variant = meta["config"]["data"].get("variant", "recall")
    for n in LOADS[variant]:
        ids, ranks = prompts(n, 256, variant=variant)
        ids = ids.to(dev)
        inp, tgt = ids[:, :-1], ids[:, 1:]
        sup = inp == ARROW
        q_pos = sup.nonzero()[:, 1].view(len(ids), -1)                  # B x 8 '->' positions
        val_pos, key_pos = 3 + 4 * ranks.to(dev), 2 + 4 * ranks.to(dev)

        def acc():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(inp)
            return ((lg.argmax(-1) == tgt) & sup).sum().item() / sup.sum().item()

        r = {"run": run.name, "run_dir": str(run), "arch": meta["arch"], "seed": meta.get("seed", run.name.split("_s")[-1]),
             "conv": meta["config"]["model"].get("attn_conv_size", 0), "n": n, "acc": acc()}
        layer = attn[0] if attn else 4
        hs = [zero_mixer(model.blocks[i]) for i in (attn or [4])]
        r["acc_attn_off" if attn else "acc_gdn4_off"] = acc()            # all attention layers zeroed
        for h in hs: h.remove()
        r["variant"] = variant
        if attn and 3 not in attn:                                        # §34: matched-depth GDN control (layer 3)
            h = zero_mixer(model.blocks[3]); r["acc_gdn3_off"] = acc(); h.remove()
        if len(attn) > 1:                                                 # §28: each attention layer alone
            for i in attn:
                h = zero_mixer(model.blocks[i]); r[f"acc_off_L{i}"] = acc(); h.remove()
        if attn and variant == "recall":                                  # key/value positions defined for recall only
            cap = {}
            hk = model.blocks[layer].mixer.register_forward_hook(lambda m, i, o: cap.__setitem__("x", i[0]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(inp)
            hk.remove()
            m, x = model.blocks[layer].mixer, cap["x"].float()
            B, T, _ = x.shape
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = m._conv(0, m.q_proj(x)).view(B, T, m.h, m.dh).transpose(1, 2).float()
                k = m._conv(1, m.k_proj(x)).view(B, T, m.h, m.dh).transpose(1, 2).float()
            cos, sin = rope_cache(T, m.dh, m.theta, x.device, q.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            bi = torch.arange(B, device=dev)[:, None]
            qq = q[bi, :, q_pos]                                         # B x 8 x H x dh
            s = torch.einsum("bqhd,bhtd->bqht", qq, k) / math.sqrt(m.dh)
            mask = torch.arange(T, device=dev)[None, None, None, :] > q_pos[:, :, None, None]
            p = s.masked_fill(mask, float("-inf")).softmax(-1)          # B x 8 x H x T
            for hh in range(m.h):
                ph = p[:, :, hh]
                r[f"val_mass_{hh}"] = ph.gather(-1, val_pos[..., None]).mean().item()
                r[f"key_mass_{hh}"] = ph.gather(-1, key_pos[..., None]).mean().item()
                r[f"val_top1_{hh}"] = (ph.argmax(-1) == val_pos).float().mean().item()
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    rows = [r for run in a.runs for r in run_one(run, dev)]
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
