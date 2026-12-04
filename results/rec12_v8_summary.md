# §34 V8: recruitment across in-context learning tasks

| task | load | recruited | n | Wilson 95% | bimodal | median acc | median attn drop | median GDN-3 drop |
|---|---|---|---|---|---|---|---|---|
| recall | N128 | 12 | 30 | [0.25, 0.58] | 83% | 0.76 | 6.6 | 0.5 |
| shift | N8 | 1 | 10 | [0.02, 0.40] | 90% | 0.10 | 0.0 | 0.2 |
| class | N64 | 0 | 1 | [0.00, 0.79] | 100% | 0.10 | 1.3 | 2.0 |

All loads (medians):

              acc  attn_drop  gdn3_drop
variant n                              
class   16   0.26       1.03       0.05
        32   0.14       1.12       0.73
        64   0.10       1.27       2.00
recall  32   0.99       2.64       0.20
        128  0.76       6.57       0.49
        256  0.46       5.00       0.54
shift   4    0.09       0.20       0.02
        8    0.10       0.00       0.17
        32   0.14       0.07       0.02

W1 (fallback: recall > shift, one-sided Fisher): 12/30 vs 1/10, p = 0.0818 -> NOT SUPPORTED
