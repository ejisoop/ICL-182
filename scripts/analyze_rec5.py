"""§27 readout: per-seed propensity under exact reruns.  python scripts/analyze_rec5.py"""
import numpy as np, pandas as pd, scipy.stats as st
def wil(k, n, method=None, z=1.96):
    ph = k / n; c = (ph + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
d = pd.read_csv("results/probe/rec5.csv"); d = d[d.n == 128]
d["rec"] = (d.acc - d.acc_attn_off) >= 0.20
k = {s: int(d[d.seed == s].rec.sum()) for s in (13, 12)}; n = {s: int((d.seed == s).sum()) for s in (13, 12)}
p = st.fisher_exact([[k[13], n[13] - k[13]], [k[12], n[12] - k[12]]])[1]
L = ["# §27 rerun propensity", ""] + [f"seed {s}: {k[s]}/{n[s]} recruited, Wilson 95% CI "
     f"{wil(k[s], n[s], method='wilson')[0]*100:.0f}-{wil(k[s], n[s], method='wilson')[1]*100:.0f}%" for s in (13, 12)]
L += [f"Fisher two-sided p = {p:.4f} -> {'PROPENSITY: seeds carry part of the outcome' if p < 0.05 else 'no propensity detected at this n'}",
      f"pooled rerun rate {sum(k.values())}/{sum(n.values())}"]
sn = pd.concat([pd.read_csv(f) for f in ("results/probe/rec4_snap.csv", "results/probe/rec5_snap.csv")])
fin = sn[sn.step == sn.groupby("run_dir").step.transform("max")].set_index("run_dir")
sn["rec"] = sn.run_dir.map(fin["drop"] >= 0.20)
L += ["", "## Early prediction, V2 + §27 snapshots pooled (exploratory)", "", "| step | AUC mass@+2/+3 | n | recruited |", "|---|---|---|---|"]
for s, g in sn[sn.step <= 3000].groupby("step"):
    y = g.rec.values.astype(bool); x = g["mass23"].values
    a = st.mannwhitneyu(x[y], x[~y]).statistic / (y.sum() * (~y).sum()) if 0 < y.sum() < len(y) else float("nan")
    L.append(f"| {s} | {a:.2f} | {len(g)} | {y.sum()} |")
open("results/rec5_summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
