"""§35 (V7) readout, as pre-registered in IMPLEMENTATION_PLAN.md §35. Writes results/v7_summary.md."""
import argparse, glob, json, os
import numpy as np
import pandas as pd

SEQUENTIAL = ["LFM2-1.2B", "Zamba2-1.2B", "granite-4.0-h-1b-base", "Nemotron-H-4B-Base-8K", "Olmo-Hybrid-7B"]
PARALLEL = ["Falcon-H1-1.5B-Base"]
CRIT, DORM, DAMAGE = 20.0, 5.0, 0.5


def md(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + [f"N{c}" for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + [f"{v:.3f}" for v in r]) + " |")
    return "\n".join(out)


def boot_ci(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = 100 * (a[idx].mean(1) - b[idx].mean(1))
    return np.percentile(d, [2.5, 97.5])


def one(d, per, tag):
    prim = d.primary_N.iloc[0]
    out = {"tag": tag, "primary_N": None if pd.isna(prim) else int(prim)}
    intact = d[d.intervention == "intact"].set_index("N")
    out["intact"] = intact.acc.to_dict()
    nll0 = intact.nll.iloc[0]
    if out["primary_N"] is None:
        return out, None
    N = out["primary_N"]
    base = per[f"intact|{N}"]
    rows = []
    for _, r in d[(d.N == N) & (d.kind != "intact")].iterrows():
        ab = per[f"{r.intervention}|{N}"]
        lo, hi = boot_ci(base, ab)
        rows.append(dict(intervention=r.intervention, kind=r.kind, acc=r.acc,
                         delta=100 * (intact.acc[N] - r.acc), ci_lo=lo, ci_hi=hi, dnll=r.nll - nll0))
    t = pd.DataFrame(rows)
    a = t[t.kind == "attn"]
    pos = a.delta.clip(lower=0)
    out.update(
        n_attn=len(a), n_crit=int((a.delta >= CRIT).sum()), n_dorm=int((a.delta < DORM).sum()),
        top_share=float(pos.max() / pos.sum()) if pos.sum() > 0 else float("nan"),
        attn_all=float(t[t.kind == "attn_all"].delta.iloc[0]),
        n_rec=int((t.kind == "rec").sum()), n_rec_crit=int(((t.kind == "rec") & (t.delta >= CRIT)).sum()),
        damage=a[(a.delta >= CRIT) & (a.dnll >= DAMAGE)].intervention.tolist(),
    )
    out["H1"] = out["n_crit"] <= out["n_attn"] / 2
    out["H2"] = out["n_dorm"] >= 1
    out["H0"] = out["attn_all"] >= CRIT
    return out, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/v7")
    ap.add_argument("--out", default="results/v7_summary.md")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    L = ["# §35 (V7) readout: ablation audit of public pretrained hybrids", "",
         f"Pre-registered thresholds: critical Δ ≥ {CRIT:.0f} pp, dormant Δ < {DORM:.0f} pp, general damage ΔNLL ≥ {DAMAGE} nats. Δ is measured at the primary N, with paired bootstrap 95% CIs.", ""]
    res = {}
    for tag in SEQUENTIAL + PARALLEL:
        f = f"{a.dir}/{tag}{a.suffix}.csv"
        if not os.path.exists(f):
            L.append(f"- {tag}: **missing**"); continue
        d = pd.read_csv(f); per = json.load(open(f"{a.dir}/{tag}{a.suffix}_per_prompt.json"))
        o, t = one(d, per, tag); res[tag] = o
        L += [f"## {tag}", "", "Intact accuracy: " + ", ".join(f"N{k} {v:.2f}" for k, v in o["intact"].items()) + f". Primary N: {o['primary_N']}.", ""]
        if t is None:
            L += ["Excluded: intact accuracy is below 0.80 at both N64 and N16.", ""]; continue
        L += [f"- Attention units: {o['n_attn']}. Critical: {o['n_crit']}. Dormant: {o['n_dorm']}. Top-unit share of the summed Δ: {o['top_share']:.2f}.",
              f"- All attention zeroed: Δ = {o['attn_all']:.1f} pp.",
              f"- Recurrent units with Δ ≥ 20 pp: {o['n_rec_crit']} / {o['n_rec']}.",
              f"- Critical attention units that are also general damage (ΔNLL ≥ {DAMAGE}): {o['damage'] or 'none'}.", "",
              "| intervention | acc | Δ pp | 95% CI | ΔNLL |", "|---|---|---|---|---|"]
        show = t[(t.kind != "rec") | (t.delta >= 10)]
        for _, r in show.iterrows():
            L.append(f"| {r.intervention} | {r.acc:.3f} | {r.delta:.1f} | [{r.ci_lo:.1f}, {r.ci_hi:.1f}] | {r.dnll:+.3f} |")
        L.append(f"\n(Recurrent units with Δ < 10 pp are omitted from the table: {int(((t.kind=='rec')&(t.delta<10)).sum())} of them.)\n")
        prof = d[d.kind.isin(["attn", "attn_all", "intact"])].pivot_table(index="intervention", columns="N", values="acc")
        L += ["Accuracy at each N (attention interventions):", "", md(prof), ""]
    inc = [t for t in SEQUENTIAL if t in res and res[t].get("primary_N") is not None]
    need = 4 if len(inc) >= 5 else (3 if len(inc) == 4 else None)
    L += ["## Pre-registered tests (sequential models)", ""]
    for H, desc in [("H1", "critical attention units ≤ half"), ("H2", "≥ 1 dormant attention unit"), ("H0", "all attention zeroed costs ≥ 20 pp (sanity)")]:
        k = sum(res[t][H] for t in inc)
        verdict = "" if H == "H0" else (f" → **{'SUPPORTED' if need and k >= need else 'NOT SUPPORTED'}** (needs ≥ {need})" if need else " → **not testable** (fewer than 4 models included)")
        L.append(f"- {H} ({desc}): holds in {k}/{len(inc)} [{', '.join(t for t in inc if res[t][H]) or '-'}]{verdict}")
    L.append("")
    open(a.out, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
