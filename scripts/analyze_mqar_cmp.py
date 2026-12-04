"""§18 step 2 readout: pure vs hybrid_middle at the chosen GDN key width, seeds 0-2, fixed MQAR test set.

    python scripts/analyze_mqar_cmp.py --width 16

Writes results/mqar_cmp_k{w}/{summary.md, summary.json, per_run_acc.csv, load_curves.png}.
Decision rules are the ones pre-registered in IMPLEMENTATION_PLAN §18 (no significance tests).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEEDS = (0, 1, 2)
ARCHS = ("pure", "hybrid_middle")
THRESH = 10.0  # pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, required=True)
    a = ap.parse_args()
    raw = Path(f"results/raw_mqar_cmp_k{a.width}")
    out = Path(f"results/mqar_cmp_k{a.width}")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(p) for p in sorted(raw.glob("*.csv"))], ignore_index=True)
    acc = df.groupby(["arch", "seed", "n"]).correct.mean().mul(100).rename("acc").reset_index()
    acc.to_csv(out / "per_run_acc.csv", index=False)
    have = set(map(tuple, acc[["arch", "seed"]].drop_duplicates().values))
    missing = [(x, s) for x in ARCHS for s in SEEDS if (x, s) not in have]
    piv = acc.pivot_table(index=["arch", "seed"], columns="n", values="acc")

    lines = [f"# §18 step 2: pure vs hybrid_middle, GDN key width {a.width}, test set (%)", ""]
    if missing:
        lines += [f"**Missing runs:** {missing}", ""]
    ns = list(piv.columns)
    lines += ["| arch | seed | " + " | ".join(f"N{n}" for n in ns) + " |", "|---|---|" + "---|" * len(ns)]
    for (arch, seed), r in piv.iterrows():
        lines.append(f"| {arch} | {seed} | " + " | ".join(f"{r[n]:.1f}" for n in ns) + " |")

    # R1: learnability (test N=8 >= 90%)
    failed = [(arch, seed) for (arch, seed), r in piv.iterrows() if r[8] < 90.0]
    lines += ["", f"R1 learnability failures (test N8 < 90%): {failed or 'none'}"]

    lines += ["", "## hybrid − pure (pp) per seed", "", "| seed | N128 | N256 | eligible |", "|---|---|---|---|"]
    diffs = {}
    for s in SEEDS:
        if ("pure", s) in piv.index and ("hybrid_middle", s) in piv.index:
            d = piv.loc[("hybrid_middle", s)] - piv.loc[("pure", s)]
            elig = ("pure", s) not in failed and ("hybrid_middle", s) not in failed
            diffs[s] = {"d128": float(d[128]), "d256": float(d[256]), "eligible": elig}
            lines.append(f"| {s} | {d[128]:+.1f} | {d[256]:+.1f} | {'yes' if elig else 'NO (R1)'} |")

    eligible = {s: v for s, v in diffs.items() if v["eligible"]}
    hits = {n: [s for s, v in eligible.items() if v[f"d{n}"] >= THRESH] for n in (128, 256)}
    if len(eligible) < len(SEEDS):
        verdict = "AMBIGUOUS: not all 3 seeds eligible; report what can be established and ask before interpreting"
    elif any(len(h) == len(SEEDS) for h in hits.values()):
        verdict = "SEPARATION: hybrid >= pure + 10 pp at the same N in all 3 seeds"
    elif any(len(h) > 0 for h in hits.values()):
        verdict = "INCONCLUSIVE: threshold met in some but not all seeds; propose more seeds"
    else:
        verdict = "NO RESCUE (conditional on the conv-transformer control passing its gate)"
    lines += ["", f"Seeds meeting the 10-pp threshold: N128 {hits[128]}, N256 {hits[256]}", "",
              f"**Pre-registered verdict: {verdict}**"]

    fig, ax = plt.subplots(figsize=(6, 4))
    for (arch, seed), r in piv.iterrows():
        ax.plot(ns, r.values, marker="o", color={"pure": "#222222", "hybrid_middle": "#b54519"}[arch],
                alpha=0.8, ls=["-", "--", ":"][seed % 3], label=f"{arch} s{seed}")
    ax.set_xscale("log", base=2); ax.set_xlabel("key-value pairs N"); ax.set_ylabel("test query accuracy (%)")
    ax.axhline(100 / 64, color="grey", lw=0.8, ls=":")
    ax.set_title(f"MQAR, GDN key width {a.width}"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(out / "load_curves.png", dpi=150)

    (out / "summary.md").write_text("\n".join(lines) + "\n")
    json.dump({"width": a.width, "diffs": diffs, "hits": hits, "r1_failed": failed, "missing": missing,
               "verdict": verdict}, open(out / "summary.json", "w"), indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
