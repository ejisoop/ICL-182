"""§35 (V7): attention/recurrent ablation audit of public pretrained hybrids.

For one model: in-context key-value retrieval accuracy (teacher-forced exact match)
and wikitext-2 NLL, intact and with each mixer's output zeroed (forward hook on the
mixer's output projection; no weight changes).

Usage: python scripts/v7_audit.py --model LiquidAI/LFM2-1.2B --out results/v7
"""
import argparse, collections, json, os, re, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots")
LOADS = (16, 64, 256)
N_PROMPTS = 200
SEED = 999
HEADER = "Here is a list of words and their secret numbers.\n"


def wt_file(split):
    snap = os.path.join(WT, os.listdir(WT)[0], "wikitext-2-raw-v1")
    return pd.read_parquet(os.path.join(snap, f"{split}-00000-of-00001.parquet"))["text"]


def key_list(n=1000):
    cnt = collections.Counter()
    for line in wt_file("train"):
        cnt.update(w for w in line.split() if re.fullmatch(r"[a-z]{4,9}", w))
    return [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def make_prompts(keys, n):
    out = []
    for j in range(N_PROMPTS):
        rng = np.random.default_rng([SEED, n, j])
        ks = rng.choice(len(keys), n, replace=False)
        vs = rng.choice(np.arange(1000, 10000), n, replace=False)
        q = int(rng.integers(n))
        body = "".join(f"{keys[k]}: {v}\n" for k, v in zip(ks, vs))
        out.append((HEADER + body + f"\n{keys[ks[q]]}:", f" {vs[q]}"))
    return out


def units(model):
    """Return (attn_units, rec_units): lists of (name, module whose output is zeroed)."""
    cfg, L = model.config, model.model.layers
    t = cfg.model_type
    A, R = [], []
    if t == "olmo_hybrid":
        for i, l in enumerate(L):
            if hasattr(l, "self_attn"): A.append((f"L{i}", l.self_attn.o_proj))
            else: R.append((f"L{i}", l.linear_attn.o_proj))
    elif t == "lfm2":
        for i, l in enumerate(L):
            if hasattr(l, "self_attn"): A.append((f"L{i}", l.self_attn.out_proj))
            else: R.append((f"L{i}", l.conv.out_proj))
    elif t == "zamba2":
        for i, l in enumerate(L):
            if i in cfg.hybrid_layer_ids:
                A.append((f"L{i}", l.linear))  # this application of the shared attention block
                R.append((f"L{i}", l.mamba_decoder.mamba.out_proj))
            else:
                R.append((f"L{i}", l.mamba.out_proj))
    elif t in ("falcon_h1", "granitemoehybrid"):
        for i, l in enumerate(L):
            if getattr(l, "self_attn", None) is not None: A.append((f"L{i}", l.self_attn.o_proj))
            if getattr(l, "mamba", None) is not None: R.append((f"L{i}", l.mamba.out_proj))
    elif t == "nemotron_h":
        for i, l in enumerate(L):
            mx = l.mixer
            if hasattr(mx, "o_proj"): A.append((f"L{i}", mx.o_proj))
            elif hasattr(mx, "in_proj"): R.append((f"L{i}", mx.out_proj))
    else:
        raise ValueError(t)
    return A, R


class Zero:
    def __init__(self, mods): self.mods, self.h = mods, []
    def __enter__(self):
        self.h = [m.register_forward_hook(lambda mod, i, o: torch.zeros_like(o)) for m in self.mods]
    def __exit__(self, *a):
        for h in self.h: h.remove()


@torch.no_grad()
def retrieval(model, tok, items, budget):
    dev = next(model.parameters()).device
    enc = []
    for p, a in items:
        pi = tok(p)["input_ids"]; fi = tok(p + a)["input_ids"]
        assert fi[:len(pi)] == pi, "prompt is not a token prefix"
        enc.append((fi, len(pi)))
    order = np.argsort([len(f) for f, _ in enc])
    correct = np.zeros(len(enc), bool)
    bs = max(1, budget // max(len(f) for f, _ in enc))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        T = max(len(enc[i][0]) for i in idx)
        ids = torch.full((len(idx), T), pad, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for r, i in enumerate(idx):
            f = enc[i][0]; ids[r, :len(f)] = torch.tensor(f); att[r, :len(f)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
        pred = logits.argmax(-1).cpu()
        for r, i in enumerate(idx):
            f, lp = enc[i]
            correct[i] = all(pred[r, t - 1].item() == f[t] for t in range(lp, len(f)))
    return correct


@torch.no_grad()
def nll(model, windows):
    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    for s in range(0, len(windows), 8):
        x = windows[s:s + 8].to(dev)
        lg = model(input_ids=x).logits.float()
        l = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        tot += l.item(); n += x[:, 1:].numel()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/v7")
    ap.add_argument("--budget", type=int, default=16384, help="tokens per batch")
    ap.add_argument("--smoke", action="store_true", help="20 prompts, N16 only, 2 ablations (pipeline check)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = a.model.split("/")[1]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    A, R = units(model)
    print(f"{tag}: {len(A)} attention units, {len(R)} recurrent units", flush=True)
    keys = key_list()
    loads = (16,) if a.smoke else LOADS
    global N_PROMPTS
    if a.smoke: N_PROMPTS = 20
    prompts = {n: make_prompts(keys, n) for n in loads}
    ids = tok("\n\n".join(t for t in wt_file("test") if t.strip()), return_tensors="pt")["input_ids"][0]
    windows = ids[: (4 if a.smoke else 64) * 512].view(-1, 512)

    rows, per = [], {}
    def run(name, kind, mods, ns):
        with Zero(mods):
            lm = nll(model, windows)
            for n in ns:
                c = retrieval(model, tok, prompts[n], a.budget)
                per[f"{name}|{n}"] = c.tolist()
                rows.append(dict(model=tag, intervention=name, kind=kind, N=n, acc=c.mean(), nll=lm))
                print(f"  {name:14s} N{n:<4d} acc {c.mean():.3f}  nll {lm:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    run("intact", "intact", [], loads)
    intact = {r["N"]: r["acc"] for r in rows}
    prim = 64 if intact.get(64, 0) >= 0.8 else (16 if intact.get(16, 0) >= 0.8 else None)
    if a.smoke: prim = 16
    print(f"  primary N = {prim}", flush=True)
    run("attn_all", "attn_all", [m for _, m in A], loads)
    for nm, m in (A[:1] if a.smoke else A):
        run(f"attn_{nm}", "attn", [m], loads)
    if prim is not None:
        for nm, m in (R[:1] if a.smoke else R):
            run(f"rec_{nm}", "rec", [m], (prim,))
    df = pd.DataFrame(rows); df["primary_N"] = prim
    sfx = "_smoke" if a.smoke else ""
    df.to_csv(f"{a.out}/{tag}{sfx}.csv", index=False)
    json.dump(per, open(f"{a.out}/{tag}{sfx}_per_prompt.json", "w"))
    print(f"done {tag} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
