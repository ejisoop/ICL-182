"""§26 early prediction: for each run's step{k}.pt snapshot (and final.pt), at N128 on 256 probe prompts:
  mass23  max over heads of mean attention mass from '->' to key+2 and key+3 (the conv-4 retrieval signature)
  drop    accuracy drop when the attention layer's output is zeroed

    python scripts/probe_snapshots.py --runs checkpoints/rec_V2_swap/* --out results/probe/rec4_snap.csv
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, ".")
import scripts.probe_attention as P  # noqa: E402
from src.models import build_model  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.training.train import model_config_from  # noqa: E402


@torch.no_grad()
def measure(model, ids, ranks, dev, offsets=(2, 3)):
    inp, tgt = ids[:, :-1], ids[:, 1:]
    sup = inp == P.ARROW
    L = model.attention_layer_indices()[0]; m = model.blocks[L].mixer

    def acc():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(inp)
        return ((lg.argmax(-1) == tgt) & sup).sum().item() / sup.sum().item()

    a0 = acc(); h = P.zero_mixer(model.blocks[L]); a1 = acc(); h.remove()
    cap = {}
    hk = m.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", i[0]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(inp)
        x = cap["x"]; B, T, _ = x.shape
        q = m._conv(0, m.q_proj(x)).view(B, T, m.h, m.dh).transpose(1, 2).float()
        k = m._conv(1, m.k_proj(x)).view(B, T, m.h, m.dh).transpose(1, 2).float()
    hk.remove()
    cos, sin = P.rope_cache(T, m.dh, m.theta, x.device, q.dtype)
    q, k = P.apply_rope(q, cos, sin), P.apply_rope(k, cos, sin)
    q_pos = sup.nonzero()[:, 1].view(B, -1); key_pos = 2 + 4 * ranks
    qq = q[torch.arange(B, device=dev)[:, None], :, q_pos]
    s = torch.einsum("bqhd,bhtd->bqht", qq, k) / math.sqrt(m.dh)
    s = s.masked_fill(torch.arange(T, device=dev)[None, None, None] > q_pos[..., None, None], float("-inf"))
    p = s.softmax(-1)
    mass = sum(p.gather(-1, (key_pos + o).clamp(max=T - 1)[:, :, None, None].expand(-1, -1, m.h, 1)).squeeze(-1)
               for o in offsets)                                           # B x 8 x H
    return a0, a1, mass.mean((0, 1)).max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offsets", type=int, nargs="+", default=[2, 3], help="key offsets summed into mass23 (default 2 3, as in §26)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    ids, ranks = P.prompts(128, 256); ids, ranks = ids.to(dev), ranks.to(dev)
    rows = []
    for run in a.runs:
        meta = json.loads((run / "metadata.json").read_text())
        model = build_model(meta["arch"], model_config_from(meta["config"])).to(dev).eval()
        cks = sorted(run.glob("step*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])) + [run / "final.pt"]
        for ck in cks:
            load_checkpoint(ck, model, restore_rng=False, map_location=dev)
            a0, a1, m23 = measure(model, ids, ranks, dev, tuple(a.offsets))
            step = int(re.findall(r"\d+", ck.stem)[0]) if ck.stem != "final" else meta.get("final_step", -1)
            rows.append({"run_dir": str(run), "seed": meta["seed"], "data_seed": meta.get("data_seed"), "step": step,
                         "acc": a0, "drop": a0 - a1, "mass23": m23})
            print(rows[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
