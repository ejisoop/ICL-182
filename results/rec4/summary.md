# §25 mirror intervention

| arm | recruited | n | seeds recruited |
|---|---|---|---|
| A (F=0) | 4 | 10 | [11, 13, 14, 18] |
| FA1000 | 1 | 10 | [11] |
| FA2000 | 0 | 10 | [] |
| GDN-off | 5 | 5 | [10, 11, 12, 13, 14] |

Q1 (primary) trend, decreasing in F: z = -2.40, one-sided p = 0.0082, Holm 0.0164 -> SUPPORTED
Q2 GDN-off > A: Fisher one-sided p = 0.0420, Holm 0.0420 -> SUPPORTED; GDN-off >= 4/5: True

# §26 init x data swap

Outcome grid (rows = init seed, cols = data seed; 1 = recruited); A outcomes: {11: 1, 12: 0, 13: 1, 15: 0}

data_seed  11  12  13  15
seed                     
11          0   0   0   0
12          0   0   0   0
13          0   1   1   0
15          0   0   0   0

Reproducibility: 3/4 diagonal reruns match A (NOT REPRODUCIBLE: nondeterminism is part of the lottery)
Off-diagonal: matches init seed's outcome 7/12 (p = 0.3872), data seed's 5/12 (p = 0.8062)
**Verdict: MIXED / INTERACTION**

## Early prediction (exploratory)

| step | AUC mass@+2/+3 | AUC ablation drop | n |
|---|---|---|---|
| 250 | 0.32 | 0.11 | 16 |
| 500 | 0.25 | 0.46 | 16 |
| 750 | 0.14 | 0.46 | 16 |
| 1000 | 0.61 | 0.32 | 16 |
| 1500 | 0.54 | 0.68 | 16 |
| 2000 | 0.82 | 0.71 | 16 |
| 3000 | 0.96 | 0.79 | 16 |
| 5000 | 1.00 | 1.00 | 16 |
