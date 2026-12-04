"""Progress-report figure: recruitment rate per condition with Wilson 95% CIs (numbers from the pre-registered readouts)."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
def wil(k, n, z=1.96):
    p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n); return c-h, c+h
panels = [
 ("(a) Stronger GDN → less recruitment\n§22/§23, 5k steps, trend p = 0.002",
  [("GDN key width 8", 4, 10), ("16", 0, 10), ("32", 0, 10), ("64", 0, 10)]),
 ("(b) GDN head start (frozen 2k steps)\n§24: k8 p = 0.002; k64 n.s.",
  [("k8, no freeze (10k)", 7, 16), ("k8, GDN frozen", 16, 16), ("k64, no freeze", 0, 10), ("k64, GDN frozen", 1, 10)]),
 ("(c) Attention delayed (steps matched)\n§25: trend p = 0.008",
  [("attention frozen 0", 4, 10), ("1k steps", 1, 10), ("2k steps", 0, 10), ("GDN never trains", 5, 5)]),
 ("(d) Same seed, exact reruns\n§27: p = 0.012 (distinct runs)",
  [("seed 13", 6, 6), ("seed 12", 0, 3)]),
]
INK, MUTED, C = "#1f1f1f", "#6b6b6b", "#2a78d6"
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
for ax, (title, rows) in zip(axes, panels):
    y = np.arange(4)[::-1][:len(rows)]
    for yi, (lab, k, n) in zip(y, rows):
        lo, hi = wil(k, n); p = k / n
        ax.barh(yi, p*100, height=0.55, color=C, alpha=0.9)
        ax.plot([lo*100, hi*100], [yi, yi], color=INK, lw=1.2)
        ax.text(102, yi, f"{k}/{n}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9, color=INK)
    ax.set_ylim(-0.6, 3.6); ax.set_xlim(0, 115); ax.set_xticks([0, 50, 100]); ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
axes[0].set_xlabel("runs where attention is recruited (%)", fontsize=9, color=INK)
fig.suptitle("Whether a GDN hybrid uses its attention layer is a race: who learns retrieval first", fontsize=11, x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig("results/recruitment/race.png", dpi=160)
