"""§19 confirmatory readout: pure vs hybrid_middle at GDN key width 8, seeds 0-7, fixed MQAR test set.

    python scripts/analyze_mqar_conf.py [--group mqar_conf_k8]

Primary (pre-registered): per seed d = hybrid - pure test accuracy at N=128 (pp); mean, 95% t-CI,
exact two-sided sign-flip p.  Rescue: CI low > 0 and mean >= 10.  No rescue: CI high < 10.
Otherwise inconclusive.  Seed pairs with a run below 90% at N=8 (R1) are excluded.
Secondary: N=256, N=64; validation N128 change 5k -> 10k per run (flag > 5 pp).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy.stats as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARCHS = ("pure", "hybrid_middle")
PRIMARY_N, SECONDARY_N = 128, (256, 64)
THRESH = 10.0


def t_ci(x):
    x = np.asarray(x, float)
    h = st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def signflip_p(x):
    x = np.asarray(x, float)
    n = len(x)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    return float((np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())


def val_change(run: Path, n=PRIMARY_N):
    p = run / "train_log.jsonl"
    if not p.exists():
        return None
    v = {r["step"]: r[f"val_acc_n{n}"] for r in map(json.loads, open(p)) if f"val_acc_n{n}" in r}
    return (v.get(10000, np.nan) - v.get(5000, np.nan)) * 100 if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="mqar_conf_k8")
    ap.add_argument("--root", default=".")
    ap.add_argument("--pure-group", default=None, help="group holding the pure runs (default: --group)")
    ap.add_argument("--hybrid-label", default="hybrid_middle")
    a = ap.parse_args()
    root = Path(a.root)
    pg = a.pure_group or a.group
    raw, out = root / f"results/raw_{a.group}", root / f"results/{a.group}"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(raw.glob("hybrid_middle_*.csv")) + sorted((root / f"results/raw_{pg}").glob("pure_*.csv"))
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    ckd = {"pure": root / f"checkpoints/{pg}", "hybrid_middle": root / f"checkpoints/{a.group}"}
    acc = df.groupby(["arch", "seed", "n"]).correct.mean().mul(100).rename("acc").reset_index()
    acc.to_csv(out / "per_run_acc.csv", index=False)
    piv = acc.pivot_table(index=["arch", "seed"], columns="n", values="acc")
    ns = list(piv.columns)
    seeds = sorted(set(s for (x, s) in piv.index if x == "pure") & set(s for (x, s) in piv.index if x == "hybrid_middle"))

    lines = [f"# {a.group}: pure ({pg}) vs hybrid_middle ({a.group}), GDN key width 8, 10k steps, test set (%)", "",
             "| arch | seed | " + " | ".join(f"N{n}" for n in ns) + " | val N128 Δ5k→10k |", "|---|---|" + "---|" * (len(ns) + 1)]
    flags = []
    for (arch, seed), r in piv.iterrows():
        dv = val_change(ckd[arch] / f"{arch}_s{seed}")
        if dv is not None and abs(dv) > 5:
            flags.append((arch, seed, round(dv, 1)))
        lines.append(f"| {arch} | {seed} | " + " | ".join(f"{r[n]:.1f}" for n in ns) +
                     f" | {'n/a' if dv is None else f'{dv:+.1f}'} |")
    failed = [(x, s) for (x, s), r in piv.iterrows() if r[8] < 90.0]
    keep = [s for s in seeds if ("pure", s) not in failed and ("hybrid_middle", s) not in failed]
    lines += ["", f"R1 learnability failures (test N8 < 90%): {failed or 'none'}; seed pairs used: {keep}",
              f"Convergence flags (|val N128 change 5k→10k| > 5 pp): {flags or 'none'}"]

    summary = {"seeds": keep, "r1_failed": failed, "convergence_flags": flags}
    lines += ["", "## hybrid − pure (pp)", "", "| seed | " + " | ".join(f"N{n}" for n in (PRIMARY_N,) + SECONDARY_N) + " |",
              "|---|" + "---|" * 3]
    d = {n: piv.loc["hybrid_middle"].loc[keep, n].values - piv.loc["pure"].loc[keep, n].values
         for n in (PRIMARY_N,) + SECONDARY_N}
    for i, s in enumerate(keep):
        lines.append(f"| {s} | " + " | ".join(f"{d[n][i]:+.1f}" for n in (PRIMARY_N,) + SECONDARY_N) + " |")
    for n in (PRIMARY_N,) + SECONDARY_N:
        m, lo, hi = t_ci(d[n]) if len(keep) > 1 else (float("nan"),) * 3
        p = signflip_p(d[n]) if keep else float("nan")
        summary[f"N{n}"] = {"mean": m, "ci": [lo, hi], "p_signflip": p, "per_seed": d[n].tolist()}
        lines.append(f"\nN{n}{' (PRIMARY)' if n == PRIMARY_N else ''}: mean {m:+.1f} pp, 95% t-CI [{lo:+.1f}, {hi:+.1f}], "
                     f"sign-flip p = {p:.4f}, n = {len(keep)} pairs")

    m, lo, hi = summary[f"N{PRIMARY_N}"]["mean"], *summary[f"N{PRIMARY_N}"]["ci"]
    if len(keep) < 6:
        verdict = "DESCRIPTIVE ONLY: fewer than 6 eligible seed pairs"
    elif lo > 0 and m >= THRESH:
        verdict = "RESCUE: CI above 0 and mean >= 10 pp"
    elif hi < THRESH:
        verdict = "NO RESCUE: an advantage of >= 10 pp is excluded (CI upper < 10)"
    else:
        verdict = "INCONCLUSIVE"
    summary["verdict"] = verdict
    lines += ["", f"**Pre-registered verdict: {verdict}**"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for (arch, seed), r in piv.iterrows():
        axes[0].plot(ns, r.values, color={"pure": "#222222", "hybrid_middle": "#b54519"}[arch], alpha=0.5, lw=1)
    for arch, c in (("pure", "#222222"), ("hybrid_middle", "#b54519")):
        axes[0].plot(ns, piv.loc[arch].mean().values, color=c, lw=2.5, marker="o", label=f"{arch} (mean)")
    axes[0].set_xscale("log", base=2); axes[0].set_xlabel("key-value pairs N"); axes[0].set_ylabel("test accuracy (%)")
    axes[0].axhline(100 / 64, color="grey", lw=0.8, ls=":"); axes[0].legend(fontsize=8)
    axes[0].set_title("(a) load curves, GDN key width 8")
    x = np.arange(len(keep))
    axes[1].bar(x, d[PRIMARY_N], color="#b54519")
    axes[1].axhline(0, color="black", lw=0.8); axes[1].axhline(THRESH, color="grey", ls="--", lw=0.8)
    axes[1].set_xticks(x, [f"s{s}" for s in keep]); axes[1].set_ylabel(f"hybrid − pure at N{PRIMARY_N} (pp)")
    axes[1].set_title(f"(b) per seed; mean {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    fig.tight_layout(); fig.savefig(out / "conf_k8.png", dpi=150)

    (out / "summary.md").write_text("\n".join(lines) + "\n")
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
