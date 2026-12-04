# §18 step 2: pure vs hybrid_middle, GDN key width 16, test set (%)

| arch | seed | N4 | N8 | N16 | N32 | N64 | N128 | N256 |
|---|---|---|---|---|---|---|---|---|
| hybrid_middle | 0 | 100.0 | 100.0 | 100.0 | 99.8 | 99.2 | 92.7 | 69.8 |
| hybrid_middle | 1 | 100.0 | 100.0 | 100.0 | 99.7 | 97.8 | 84.0 | 55.8 |
| hybrid_middle | 2 | 100.0 | 100.0 | 100.0 | 100.0 | 98.9 | 94.3 | 72.7 |
| pure | 0 | 100.0 | 100.0 | 100.0 | 99.9 | 98.1 | 91.0 | 64.8 |
| pure | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 | 94.8 | 75.8 |
| pure | 2 | 100.0 | 100.0 | 99.9 | 99.6 | 96.5 | 81.6 | 52.6 |

R1 learnability failures (test N8 < 90%): none

## hybrid − pure (pp) per seed

| seed | N128 | N256 | eligible |
|---|---|---|---|
| 0 | +1.8 | +5.0 | yes |
| 1 | -10.7 | -20.1 | yes |
| 2 | +12.7 | +20.1 | yes |

Seeds meeting the 10-pp threshold: N128 [2], N256 [2]

**Pre-registered verdict: INCONCLUSIVE: threshold met in some but not all seeds; propose more seeds**
