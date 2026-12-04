"""§34 V8 readout. Recruited = attention-zeroing drop >= 20 pp at the primary load (recall N128, shift N8, class N64).
W1: with only recall + shift through the gate -> one-sided Fisher, recall > shift (pre-registered fallback).
    python scripts/analyze_rec12.py [--v8 results/probe/rec12.csv --recall results/probe/rec12_recall.csv]"""
import argparse
import numpy as np, pandas as pd, scipy.stats as st

ap = argparse.ArgumentParser()
ap.add_argument("--v8", default="results/probe/rec12.csv"); ap.add_argument("--recall", default="results/probe/rec12_recall.csv")
ap.add_argument("--out", default="results/rec12_v8_summary.md"); a = ap.parse_args()
PRIMARY = {"recall": 128, "shift": 8, "class": 64}
d = pd.concat([pd.read_csv(a.v8), pd.read_csv(a.recall)]); d["variant"] = d["variant"].fillna("recall")
d["attn_drop"] = (d.acc - d.acc_attn_off) * 100; d["gdn3_drop"] = (d.acc - d.acc_gdn3_off) * 100

def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h

L = ["# §34 V8: recruitment across in-context learning tasks", "", "| task | load | recruited | n | Wilson 95% | bimodal | median acc | median attn drop | median GDN-3 drop |", "|---|---|---|---|---|---|---|---|---|"]
P = {}
for v, n in PRIMARY.items():
    g = d[(d.variant == v) & (d.n == n)]
    if g.empty: continue
    k = int((g.attn_drop >= 20).sum()); P[v] = (k, len(g)); lo, hi = wilson(k, len(g))
    bi = ((g.attn_drop <= 5) | (g.attn_drop >= 50)).mean()
    L.append(f"| {v} | N{n} | {k} | {len(g)} | [{lo:.2f}, {hi:.2f}] | {bi:.0%} | {g.acc.median():.2f} | {g.attn_drop.median():.1f} | {g.gdn3_drop.median():.1f} |")
L += ["", "All loads (medians):", "", d.groupby(["variant", "n"])[["acc", "attn_drop", "gdn3_drop"]].median().round(2).to_string(), ""]
if "recall" in P and "shift" in P:
    (k1, n1), (k2, n2) = P["recall"], P["shift"]
    _, p = st.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater")
    L.append(f"W1 (fallback: recall > shift, one-sided Fisher): {k1}/{n1} vs {k2}/{n2}, p = {p:.4f} -> {'SUPPORTED' if p < 0.05 else 'NOT SUPPORTED'}")
open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
