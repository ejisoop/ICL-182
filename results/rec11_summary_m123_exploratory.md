# §32 clean early warning (20 fresh config-A seeds)

Recruited 8/20; seeds [106, 108, 111, 112, 114, 115, 117, 119]

| step | AUC mass23 | AUC drop | AUC val acc | n |
|---|---|---|---|---|
| 500 | 0.59 | 0.19 | 0.49 | 20 |
| 1000 | 0.65 | 0.22 | 0.32 | 20 |
| 1500 | 0.76 | 0.57 | 0.47 | 20 |
| 2000 | 0.77 | 0.63 | 0.55 | 20 |
| 3000 | 0.96 | 0.83 | 0.79 | 20 |
| 5000 | 1.00 | 1.00 | 0.95 | 20 |

E1 (primary) mass23 @2000: AUC 0.77 [0.48, 1.00], one-sided p = 0.0237, Holm 0.0473 -> SUPPORTED
E2 mass23 @1000: AUC 0.65 [0.33, 0.90], one-sided p = 0.1527, Holm 0.1527 -> NOT SUPPORTED
Earliest step with perfect mass23 separation: 5000
