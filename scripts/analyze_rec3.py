"""§24 readout.  python scripts/analyze_rec3.py --probe results/probe/rec3.csv"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, scipy.stats as st


def wilson(x, n, z=1.959964):
    p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def curve(rd):
    return {r["step"]: r["val_acc_n256"] for r in map(json.loads, open(Path(rd) / "train_log.jsonl")) if "val_acc_n256" in r}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probe", default="results/probe/rec3.csv"); a = ap.parse_args()
    df = pd.read_csv(a.probe)
    w = df.pivot_table(index="run_dir", columns="n", values=["acc", "acc_attn_off"])
    rows = []
    for rd in w.index:
        c = curve(rd)
        on = next((s for s in sorted(c) if c[s] >= 0.9), None)
        rows.append({"cond": Path(rd).parent.name.removeprefix("rec_"), "seed": int(Path(rd).name.split("_s")[-1]),
                     "acc128": w.loc[rd, ("acc", 128)] * 100, "acc256": w.loc[rd, ("acc", 256)] * 100,
                     "drop128": (w.loc[rd, ("acc", 128)] - w.loc[rd, ("acc_attn_off", 128)]) * 100,
                     "onset_n256_90": on, "max_val256": max(c.values()) * 100})
    r = pd.DataFrame(rows); r["recruited"] = r.drop128 >= 20
    out = Path("results/rec3"); out.mkdir(parents=True, exist_ok=True); r.to_csv(out / "per_run.csv", index=False)
    L = ["# §24", "", r.sort_values(["cond", "seed"]).round(1).to_string(index=False), ""]
    R = r[r.cond == "R_conv_k8_10k"].set_index("seed").recruited; G = r[r.cond == "G_conv_k8_10k_freeze"].set_index("seed").recruited
    G64 = r[r.cond == "G64_conv_k64_freeze"].recruited
    lo, hi = wilson(R.sum(), len(R))
    L += [f"R recruited {R.sum()}/{len(R)} = {R.mean()*100:.0f}% (Wilson 95% CI {lo*100:.0f}–{hi*100:.0f}%)",
          f"G recruited {G.sum()}/{len(G)}; G64 recruited {G64.sum()}/{len(G64)} (§22-B: 0/10)"]
    s = sorted(set(R.index) & set(G.index)); b = int(sum(G[x] and not R[x] for x in s)); c_ = int(sum(R[x] and not G[x] for x in s))
    p2 = st.binomtest(b, b + c_, 0.5, alternative="greater").pvalue if b + c_ else 1.0
    p3 = st.fisher_exact([[int(G64.sum()), len(G64) - int(G64.sum())], [0, 10]], alternative="greater")[1]
    ps = [p2, p3]; o = np.argsort(ps); holm = [0, 0]; m = 0
    for i, j in enumerate(o):
        m = max(m, min(1, (2 - i) * ps[j])); holm[j] = m
    L += [f"P2 G > R paired: discordant G-only {b}, R-only {c_}; exact McNemar one-sided p = {p2:.4f}, Holm {holm[0]:.4f} -> {'SUPPORTED' if holm[0] < .05 else 'not shown'}",
          f"P3 G64 > B: Fisher one-sided p = {p3:.4f}, Holm {holm[1]:.4f} -> {'SUPPORTED' if holm[1] < .05 else 'not shown'}"]
    # marker validity and cumulative curves (width 8 only)
    k8 = r[r.cond != "G64_conv_k64_freeze"]
    agree = ((k8.onset_n256_90.notna()) == k8.recruited).mean()
    L += ["", f"Marker check (val N256 >= 90% ever vs probe recruited), width 8: agreement {agree*100:.0f}%"]
    steps = list(range(500, 10001, 500))
    for cond in ("R_conv_k8_10k", "G_conv_k8_10k_freeze"):
        x = k8[k8.cond == cond]
        L.append(f"{cond} cumulative recruited by step: " + " ".join(f"{s//1000 if s % 1000 == 0 else s/1000:g}k:{int((x.onset_n256_90 <= s).sum())}" for s in steps[1::2]))
    g = k8[(k8.cond == "G_conv_k8_10k_freeze") & k8.recruited]
    L.append(f"G recruited during freeze (onset <= 2000): {int((g.onset_n256_90 <= 2000).sum())}/{len(g)}")
    json.dump({"R": [int(R.sum()), len(R)], "G": [int(G.sum()), len(G)], "G64": [int(G64.sum()), len(G64)],
               "p2": p2, "p3": p3, "holm": holm}, open(out / "summary.json", "w"), indent=1)
    (out / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
