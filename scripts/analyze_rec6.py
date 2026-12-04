"""§28 readout: two attention layers vs one.  python scripts/analyze_rec6.py"""
import pandas as pd, scipy.stats as st
d = pd.read_csv("results/probe/rec6.csv"); d = d[d.n == 128].copy()
A = pd.read_csv("results/probe/rec.csv"); A = A[(A.n == 128) & A.run_dir.str.contains("rec_A_conv_k8")]
d["rec"] = (d.acc - d.acc_attn_off) >= 0.20; A["rec"] = (A.acc - A.acc_attn_off) >= 0.20
for L in (4, 6):
    d[f"drop_L{L}"] = (d.acc - d[f"acc_off_L{L}"]) * 100
d["drop_both"] = (d.acc - d.acc_attn_off) * 100
d["redundant"] = d.rec & (d.drop_L4 <= 5) & (d.drop_L6 <= 5)
p = st.fisher_exact([[d.rec.sum(), (~d.rec).sum()], [A.rec.sum(), (~A.rec).sum()]], alternative="greater")[1]
L = ["# §28 two attention layers (4 and 6) vs one (layer 4, §22-A)", "",
     d[["seed", "acc", "drop_both", "drop_L4", "drop_L6", "rec", "redundant"]].round(2).to_string(index=False), "",
     f"multi recruited {int(d.rec.sum())}/{len(d)} vs A {int(A.rec.sum())}/{len(A)}; Fisher one-sided p = {p:.4f} -> "
     f"R1 {'SUPPORTED' if p < 0.05 else 'NOT SUPPORTED'} (independent-race prediction 64%)",
     f"carried by L4: {int((d.drop_L4 >= 20).sum())}, by L6: {int((d.drop_L6 >= 20).sum())}, redundant: {int(d.redundant.sum())}"]
open("results/rec6_summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
