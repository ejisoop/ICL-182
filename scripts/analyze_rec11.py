"""§32 pre-registered readout: early-warning AUCs on 20 fresh config-A seeds.
    python scripts/analyze_rec11.py [--probe results/probe/rec11.csv --snap results/probe/rec11_snap.csv]"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, scipy.stats as st

ap = argparse.ArgumentParser()
ap.add_argument("--probe", default="results/probe/rec11.csv"); ap.add_argument("--snap", default="results/probe/rec11_snap.csv")
ap.add_argument("--out", default="results/rec11_summary.md"); a = ap.parse_args()

d = pd.read_csv(a.probe); d = d[d.n == 128]
rec = dict(zip(d.run_dir, (d.acc - d.acc_attn_off) >= 0.20))
sn = pd.read_csv(a.snap); sn["rec"] = sn.run_dir.map(rec); sn = sn.dropna(subset=["rec"]); sn["rec"] = sn.rec.astype(bool)
va = []  # validation accuracy at N128 from train logs, at snapshot steps
for r in rec:
    for line in open(Path(r) / "train_log.jsonl"):
        j = json.loads(line)
        if "val_acc_n128" in j: va.append({"run_dir": r, "step": j["step"], "val": j["val_acc_n128"]})
sn = sn.merge(pd.DataFrame(va), on=["run_dir", "step"], how="left")

def auc(y, x):
    y, x = np.asarray(y, bool), np.asarray(x, float)
    if y.all() or (~y).all() or np.isnan(x).any(): return float("nan"), float("nan")
    u = st.mannwhitneyu(x[y], x[~y], alternative="greater"); return u.statistic / (y.sum() * (~y).sum()), u.pvalue

def boot(y, x, B=2000, seed=0):
    rng = np.random.default_rng(seed); y, x = np.asarray(y, bool), np.asarray(x, float); out = []
    while len(out) < B:
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or (~y[i]).all(): continue
        out.append(auc(y[i], x[i])[0])
    return np.percentile(out, [2.5, 97.5])

k, n = sum(rec.values()), len(rec)
L = ["# §32 clean early warning (20 fresh config-A seeds)", "", f"Recruited {k}/{n}; seeds {sorted(int(s) for s in d[(d.acc - d.acc_attn_off) >= 0.2].seed)}", ""]
powered = min(k, n - k) >= 4
L += ["| step | AUC mass23 | AUC drop | AUC val acc | n |", "|---|---|---|---|---|"]
for s, g in sn.groupby("step"):
    L.append(f"| {s} | {auc(g.rec, g.mass23)[0]:.2f} | {auc(g.rec, g['drop'])[0]:.2f} | {auc(g.rec, g.val)[0]:.2f} | {len(g)} |")
if powered:
    res = {}
    for s in (2000, 1000):
        g = sn[sn.step == s]; A, p = auc(g.rec, g.mass23); res[s] = (A, p, boot(g.rec, g.mass23))
    p2, p1 = res[2000][1], res[1000][1]; adj2 = min(1, 2 * min(p1, p2)) if p2 <= p1 else max(min(1, 2 * p1), p2)
    adj1 = min(1, 2 * min(p1, p2)) if p1 < p2 else max(min(1, 2 * p2), p1)
    L += ["", f"E1 (primary) mass23 @2000: AUC {res[2000][0]:.2f} [{res[2000][2][0]:.2f}, {res[2000][2][1]:.2f}], one-sided p = {p2:.4f}, Holm {adj2:.4f} -> {'SUPPORTED' if adj2 < 0.05 else 'NOT SUPPORTED'}",
          f"E2 mass23 @1000: AUC {res[1000][0]:.2f} [{res[1000][2][0]:.2f}, {res[1000][2][1]:.2f}], one-sided p = {p1:.4f}, Holm {adj1:.4f} -> {'SUPPORTED' if adj1 < 0.05 else 'NOT SUPPORTED'}"]
else:
    L += ["", f"GATE: minority class {min(k, n - k)} < 4 -> E1/E2 underpowered, not tested"]
sep = [s for s, g in sn.groupby("step") if g[g.rec].mass23.min() > g[~g.rec].mass23.max()]
L += [f"Earliest step with perfect mass23 separation: {min(sep) if sep else 'none'}"]
Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))
