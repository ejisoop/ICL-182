# §33 recurrent-path accuracy (acc with attention zeroed, N128) vs later recruitment

Floor gate: non-recruited median at 1000 = 0.147 -> passes

| step | median recruited | median not | AUC (lower in recruited) | one-sided p |
|---|---|---|---|---|
| 500 | 0.047 | 0.042 | 0.42 | 0.7441 |
| 1000 | 0.105 | 0.147 | 0.76 | 0.0287 |
| 1500 | 0.150 | 0.284 | 0.95 | 0.0002 |
| 2000 | 0.167 | 0.388 | 0.94 | 0.0002 |
| 3000 | 0.034 | 0.541 | 0.96 | 0.0004 |
| 5000 | 0.021 | 0.695 | 0.97 | 0.0003 |

F1 (primary) step 1000: AUC 0.76, one-sided p = 0.0287 -> SUPPORTED

Recruited runs: recurrent-path acc at last pre-onset snapshot vs non-recruited median at that step

seed 106: step 2000: 0.173 vs 0.388
seed 108: step 500: 0.052 vs 0.042
seed 111: step 2000: 0.160 vs 0.388
seed 112: step 1500: 0.204 vs 0.284
seed 114: step 1000: 0.090 vs 0.147
seed 115: step 3000: 0.306 vs 0.541
seed 117: step 1000: 0.119 vs 0.147
seed 119: step 3000: 0.380 vs 0.541
