"""§22 readout: attention-recruitment rates by condition.  python scripts/analyze_rec.py [--probe results/probe/rec.csv]"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, scipy.stats as st

CONDS = ["A_conv_k8", "B_conv_k64", "C_conv_k8_bigN", "D_plain_k8_bigN"]
CONTRASTS = [("B_conv_k64", "A_conv_k8", "less"), ("C_conv_k8_bigN", "A_conv_k8", "greater"),
             ("D_plain_k8_bigN", "C_conv_k8_bigN", "less")]


def newcombe(x1, n1, x2, n2, z=1.959964):
    def wilson(x, n):
        p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - h, c + h
    p1, p2 = x1 / n1, x2 / n2
    (l1, u1), (l2, u2) = wilson(x1, n1), wilson(x2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def onset(run):
    for r in map(json.loads, open(run / "train_log.jsonl")):
        if r.get("val_acc_n128", 0) >= 0.9:
            return r["step"]
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probe", default="results/probe/rec.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.probe)
    w = df.pivot_table(index="run_dir", columns="n", values=["acc", "acc_attn_off"])
    top1 = df[df.n == 128].set_index("run_dir").filter(like="val_top1_").max(axis=1)
    rows = []
    for rd in w.index:
        cond = Path(rd).parent.name.removeprefix("rec_")
        drop = (w.loc[rd, ("acc", 128)] - w.loc[rd, ("acc_attn_off", 128)]) * 100
        rows.append({"cond": cond, "run": Path(rd).name, "acc128": w.loc[rd, ("acc", 128)] * 100,
                     "acc256": w.loc[rd, ("acc", 256)] * 100, "drop128": drop, "recruited": drop >= 20,
                     "top1_max_head": top1[rd], "onset": onset(Path(rd))})
    r = pd.DataFrame(rows).sort_values(["cond", "run"])
    out = Path("results/rec"); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "per_run.csv", index=False)
    lines = ["# §22 recruitment", "", r.round(1).to_string(index=False), "", "| condition | recruited | n |", "|---|---|---|"]
    k = {c: (int(r[r.cond == c].recruited.sum()), int((r.cond == c).sum())) for c in CONDS}
    lines += [f"| {c} | {k[c][0]} | {k[c][1]} |" for c in CONDS]
    ps = []
    for x, y, alt in CONTRASTS:
        (a1, n1), (a2, n2) = k[x], k[y]
        p = st.fisher_exact([[a1, n1 - a1], [a2, n2 - a2]], alternative=alt)[1] if n1 and n2 else float("nan")
        ps.append(p)
    order = np.argsort(ps); m = len(ps); holm = [None] * m; run_max = 0
    for i, j in enumerate(order):
        run_max = max(run_max, min(1, (m - i) * ps[j])); holm[j] = run_max
    lines += ["", "| contrast | diff (pp) | 95% Newcombe CI | Fisher p (1-sided) | Holm p | supported |", "|---|---|---|---|---|---|"]
    for (x, y, alt), p, hp in zip(CONTRASTS, ps, holm):
        d, lo, hi = newcombe(k[x][0], k[x][1], k[y][0], k[y][1])
        lines.append(f"| {x} {'<' if alt == 'less' else '>'} {y} | {d*100:+.0f} | [{lo*100:+.0f}, {hi*100:+.0f}] | {p:.4f} | {hp:.4f} | {'yes' if hp < 0.05 else 'not shown'} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
