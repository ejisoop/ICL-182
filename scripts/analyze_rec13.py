"""§34b V8 readout (pre-registered). Recall arm = §24 R control (10k steps); class/shift at 20k steps.
Analysis set: runs with probe acc >= 0.50 at the primary load (recall unfiltered). Recruited = attention drop >= 20 pp.
W1b: one-sided Cochran-Armitage, decreasing over recall -> class -> shift; Fisher recall > task if one task failed its gate.
    python scripts/analyze_rec13.py --v8 results/probe/rec13.csv --recall results/probe/rec13_recall.csv"""
import argparse
import numpy as np, pandas as pd, scipy.stats as st

ap = argparse.ArgumentParser()
ap.add_argument("--v8", default="results/probe/rec13.csv"); ap.add_argument("--recall", default="results/probe/rec13_recall.csv")
ap.add_argument("--tasks", nargs="+", default=["recall", "class", "shift"], help="tasks that passed their gate, in order")
ap.add_argument("--out", default="results/rec13_summary.md"); a = ap.parse_args()
PRIMARY = {"recall": 128, "class": 32, "shift": 8}
d = pd.concat([pd.read_csv(a.v8), pd.read_csv(a.recall)]); d["variant"] = d["variant"].fillna("recall")
d["attn_drop"] = (d.acc - d.acc_attn_off) * 100; d["gdn3_drop"] = (d.acc - d.acc_gdn3_off) * 100
d = d[d.apply(lambda r: r.n == PRIMARY.get(r.variant), axis=1)].copy()
d["learned"] = (d.variant == "recall") | (d.acc >= 0.5)
d["carrier"] = np.select([(d.attn_drop >= 20) & (d.gdn3_drop >= 20), d.attn_drop >= 20, d.gdn3_drop >= 20],
                         ["both", "attention", "GDN-3"], "neither")

def wilson(k, n, z=1.96):
    if n == 0: return float("nan"), float("nan")
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h

def ca_decreasing(x, n, s):
    x, n, s = map(lambda v: np.asarray(v, float), (x, n, s)); N, p = n.sum(), x.sum() / n.sum()
    T = (s * (x - n * p)).sum(); var = p * (1 - p) * ((n * s ** 2).sum() - (n * s).sum() ** 2 / N)
    z = T / np.sqrt(var) if var > 0 else float("nan"); return z, st.norm.cdf(z)

L = ["# §34b V8 across in-context learning tasks", "",
     "| task | load | learned | recruited | Wilson 95% | bimodal | median attn drop | median GDN-3 drop | carriers |",
     "|---|---|---|---|---|---|---|---|---|"]
K = {}
for v in a.tasks:
    g = d[d.variant == v]; gl = g[g.learned]; k = int((gl.attn_drop >= 20).sum()); K[v] = (k, len(gl))
    lo, hi = wilson(k, len(gl)); bi = ((gl.attn_drop <= 5) | (gl.attn_drop >= 50)).mean()
    L.append(f"| {v} | N{PRIMARY[v]} | {len(gl)}/{len(g)} | {k}/{len(gl)} | [{lo:.2f}, {hi:.2f}] | {bi:.0%} | "
             f"{gl.attn_drop.median():.1f} | {gl.gdn3_drop.median():.1f} | { {k: int(c) for k, c in gl.carrier.value_counts().items()} } |")
L += ["", "Per run (new tasks):", "", d[d.variant != "recall"][["variant", "seed", "acc", "attn_drop", "gdn3_drop", "learned", "carrier"]]
      .sort_values(["variant", "seed"]).round(2).to_string(index=False), ""]
if len(a.tasks) == 3:
    z, p = ca_decreasing([K[v][0] for v in a.tasks], [K[v][1] for v in a.tasks], [0, 1, 2])
    L.append(f"W1b Cochran-Armitage decreasing recall->class->shift: z = {z:.2f}, one-sided p = {p:.4f} -> {'SUPPORTED' if p < 0.05 else 'NOT SUPPORTED'}")
elif len(a.tasks) == 2:
    (k1, n1), (k2, n2) = K[a.tasks[0]], K[a.tasks[1]]
    _, p = st.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater")
    L.append(f"W1b (fallback) Fisher {a.tasks[0]} > {a.tasks[1]}: {k1}/{n1} vs {k2}/{n2}, p = {p:.4f} -> {'SUPPORTED' if p < 0.05 else 'NOT SUPPORTED'}")
open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
