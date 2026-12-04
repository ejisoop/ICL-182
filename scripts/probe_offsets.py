"""§21 add-on (exploratory): where does a recruited attention layer look?  For each '->' query, the offset of the
top-1 attended position relative to the bound key token (0 = key, +1 = value, +2 = ';', +3 = next 'M'), per head.
    python scripts/probe_offsets.py RUN [RUN ...]"""
import sys, collections
from pathlib import Path
import torch
sys.path.insert(0, ".")
import scripts.probe_attention as P
from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.training.train import model_config_from
import json, math

dev = torch.device("cuda")
for run in map(Path, sys.argv[1:]):
    meta = json.loads((run / "metadata.json").read_text())
    model = build_model(meta["arch"], model_config_from(meta["config"])).to(dev).eval()
    load_checkpoint(run / "final.pt", model, restore_rng=False, map_location=dev)
    L = model.attention_layer_indices()[0]; m = model.blocks[L].mixer
    ids, ranks = P.prompts(128, 128); ids = ids.to(dev); inp = ids[:, :-1]
    q_pos = (inp == P.ARROW).nonzero()[:, 1].view(len(ids), -1); key_pos = 2 + 4 * ranks.to(dev)
    cap = {}
    h = m.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", i[0]))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(inp)
        x = cap["x"]; B, T, _ = x.shape
        q = m._conv(0, m.q_proj(x)).view(B, T, m.h, m.dh).transpose(1, 2).float()
        k = m._conv(1, m.k_proj(x)).view(B, T, m.h, m.dh).transpose(1, 2).float()
    h.remove()
    cos, sin = P.rope_cache(T, m.dh, m.theta, x.device, q.dtype); q, k = P.apply_rope(q, cos, sin), P.apply_rope(k, cos, sin)
    qq = q[torch.arange(B, device=dev)[:, None], :, q_pos]
    s = torch.einsum("bqhd,bhtd->bqht", qq, k) / math.sqrt(m.dh)
    s = s.masked_fill(torch.arange(T, device=dev)[None, None, None] > q_pos[..., None, None], float("-inf"))
    p = s.softmax(-1); top = p.argmax(-1)                                    # B x 8 x H
    off = top - key_pos[..., None]
    out = []
    for hh in range(m.h):
        c = collections.Counter(off[..., hh].flatten().tolist()); n = sum(c.values())
        mass = {o: p[..., hh, :].gather(-1, (key_pos + o).clamp(0, T - 1)[..., None]).mean().item() for o in range(0, 4)}
        out.append(f"h{hh}: top1 offsets " + ", ".join(f"{o:+d}:{v/n:.2f}" for o, v in c.most_common(3)) +
                   " | mass@key+0..3 " + " ".join(f"{mass[o]:.2f}" for o in range(4)))
    print(run.parent.name, run.name, "\n  " + "\n  ".join(out))
