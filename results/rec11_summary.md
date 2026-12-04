# §32 clean early warning (20 fresh config-A seeds)

Recruited 8/20; seeds [106, 108, 111, 112, 114, 115, 117, 119]

| step | AUC mass23 | AUC drop | AUC val acc | n |
|---|---|---|---|---|
| 500 | 0.45 | 0.16 | 0.49 | 20 |
| 1000 | 0.68 | 0.23 | 0.32 | 20 |
| 1500 | 0.68 | 0.56 | 0.47 | 20 |
| 2000 | 0.64 | 0.65 | 0.55 | 20 |
| 3000 | 0.76 | 0.83 | 0.79 | 20 |
| 5000 | 0.67 | 1.00 | 0.95 | 20 |

E1 (primary) mass23 @2000: AUC 0.64 [0.34, 0.88], one-sided p = 0.1716, Holm 0.2083 -> NOT SUPPORTED
E2 mass23 @1000: AUC 0.68 [0.40, 0.91], one-sided p = 0.1041, Holm 0.2083 -> NOT SUPPORTED
Earliest step with perfect mass23 separation: none
