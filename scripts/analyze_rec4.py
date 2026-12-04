"""§25/§26 pre-registered readout.

    python scripts/analyze_rec4.py --probe results/probe/rec4.csv [--snap results/probe/rec4_snap.csv]

Recruited = attention-zeroing drop at N128 >= 20 pp (final checkpoint, §21 probe).
§25: Q1 Cochran-Armitage trend (decreasing over freeze_attn 0/1000/2000; F=0 is §22-A from results/probe/rec.csv),
     Q2 one-sided Fisher GDN-off > A; Holm over Q1, Q2.
§26: reproducibility of diagonal reruns, init- vs data-determination on off-diagonal runs, early-prediction AUCs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

THR = 0.20


def recruited(df):
    d = df[df.n == 128].copy()
    d["rec"] = (d.acc - d.acc_attn_off) >= THR
    d["group"] = d.run_dir.map(lambda p: Path(p).parent.name)
    d["data_seed"] = d.run_dir.map(lambda p: json.loads((Path(p) / "metadata.json").read_text()).get("data_seed"))
    return d


def ca_trend_decreasing(counts, ns, scores):
    """One-sided Cochran-Armitage test for a decreasing proportion; returns (z, p)."""
    x, n, s = map(lambda a: np.asarray(a, float), (counts, ns, scores))
    N, p = n.sum(), x.sum() / n.sum()
    T = (s * (x - n * p)).sum()
    var = p * (1 - p) * ((n * s ** 2).sum() - (n * s).sum() ** 2 / N)
    z = T / np.sqrt(var) if var > 0 else float("nan")
    return float(z), float(st.norm.cdf(z))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k])); adj[k] = run
    return adj


def auc(y, x):
    y = np.asarray(y, bool); x = np.asarray(x, float)
    if y.all() or (~y).all():
        return float("nan")
    return float(st.mannwhitneyu(x[y], x[~y]).statistic / (y.sum() * (~y).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, default=Path("results/probe/rec4.csv"))
    ap.add_argument("--base", type=Path, default=Path("results/probe/rec.csv"))
    ap.add_argument("--snap", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/rec4"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = recruited(pd.read_csv(a.probe))
    A = recruited(pd.read_csv(a.base)); A = A[A.group == "rec_A_conv_k8"]
    d.to_csv(a.out / "per_run.csv", index=False)
    L, S = [], {}

    # ---- §25
    arms = [("A (F=0)", A), ("FA1000", d[d.group == "rec_V1_fa1000"]), ("FA2000", d[d.group == "rec_V1_fa2000"])]
    L += ["# §25 mirror intervention", "", "| arm | recruited | n | seeds recruited |", "|---|---|---|---|"]
    for nm, g in arms + [("GDN-off", d[d.group == "rec_V1_gdn_off"])]:
        L.append(f"| {nm} | {int(g.rec.sum())} | {len(g)} | {sorted(g[g.rec].seed.astype(int).tolist())} |")
    z, p1 = ca_trend_decreasing([g.rec.sum() for _, g in arms], [len(g) for _, g in arms], [0, 1, 2])
    off = d[d.group == "rec_V1_gdn_off"]
    _, p2 = st.fisher_exact([[off.rec.sum(), len(off) - off.rec.sum()], [A.rec.sum(), len(A) - A.rec.sum()]],
                            alternative="greater")
    adj = holm(np.array([p1, p2]))
    S["s25"] = {"Q1_z": z, "Q1_p": p1, "Q2_p": p2, "holm": adj.tolist(), "gdn_off_rec": int(off.rec.sum()),
                "gdn_off_n": len(off)}
    L += ["", f"Q1 (primary) trend, decreasing in F: z = {z:.2f}, one-sided p = {p1:.4f}, Holm {adj[0]:.4f} -> "
              f"{'SUPPORTED' if adj[0] < 0.05 else 'NOT SUPPORTED'}",
          f"Q2 GDN-off > A: Fisher one-sided p = {p2:.4f}, Holm {adj[1]:.4f} -> "
          f"{'SUPPORTED' if adj[1] < 0.05 else 'NOT SUPPORTED'}; GDN-off >= 4/5: {off.rec.sum() >= 4}"]

    # ---- §26
    V = d[d.group == "rec_V2_swap"].copy()
    aout = dict(zip(A.seed.astype(int), A.rec))
    V["seed"] = V.seed.astype(int); V["data_seed"] = V.data_seed.astype(int)
    diag, offd = V[V.seed == V.data_seed], V[V.seed != V.data_seed]
    rep = int(sum(r.rec == aout[r.seed] for r in diag.itertuples()))
    mi = int(sum(r.rec == aout[r.seed] for r in offd.itertuples()))
    md = int(sum(r.rec == aout[r.data_seed] for r in offd.itertuples()))
    n = len(offd)
    pi, pd_ = (st.binomtest(k, n, 0.5, alternative="greater").pvalue if n else float("nan") for k in (mi, md))
    verdict = ("INIT-DETERMINED" if mi >= 11 else "DATA-DETERMINED" if md >= 11 else "MIXED / INTERACTION")
    S["s26"] = {"reproduced": rep, "n_diag": len(diag), "match_init": mi, "match_data": md, "n_off": n,
                "p_init": pi, "p_data": pd_, "verdict": verdict}
    grid = V.pivot_table(index="seed", columns="data_seed", values="rec", aggfunc="first")
    L += ["", "# §26 init x data swap", "", "Outcome grid (rows = init seed, cols = data seed; 1 = recruited); "
          f"A outcomes: { {k: int(v) for k, v in aout.items() if k in (11, 12, 13, 15)} }", "",
          grid.astype("Int64").to_string(), "",
          f"Reproducibility: {rep}/{len(diag)} diagonal reruns match A "
          f"{'(OK)' if rep == len(diag) else '(NOT REPRODUCIBLE: nondeterminism is part of the lottery)'}",
          f"Off-diagonal: matches init seed's outcome {mi}/{n} (p = {pi:.4f}), data seed's {md}/{n} (p = {pd_:.4f})",
          f"**Verdict: {verdict}**"]

    if a.snap and a.snap.exists():
        sn = pd.read_csv(a.snap)
        fin = dict(zip(V.run_dir, V.rec))
        sn["rec"] = sn.run_dir.map(fin)
        sn = sn.dropna(subset=["rec"])
        L += ["", "## Early prediction (exploratory)", "", "| step | AUC mass@+2/+3 | AUC ablation drop | n |", "|---|---|---|---|"]
        S["auc"] = {}
        for s, g in sn.groupby("step"):
            a1, a2 = auc(g.rec, g["mass23"]), auc(g.rec, g["drop"])
            S["auc"][int(s)] = [a1, a2]
            L.append(f"| {s} | {a1:.2f} | {a2:.2f} | {len(g)} |")
    (a.out / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(S, open(a.out / "summary.json", "w"), indent=2, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
