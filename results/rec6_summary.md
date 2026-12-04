# §28 two attention layers (4 and 6) vs one (layer 4, §22-A)

 seed  acc  drop_both  drop_L4  drop_L6   rec  redundant
   10 0.16      -0.54    -0.15     0.05 False      False
   11 1.00      97.90    98.00     0.00  True      False
   12 0.73       0.24    -0.15     0.29 False      False
   13 1.00      98.73     0.00    98.88  True      False
   14 0.98      94.87     1.61    96.19  True      False
   15 0.83       5.13     1.76     3.76 False      False
   16 1.00      98.34     0.00    59.28  True      False
   17 0.78      11.52     0.78    12.01 False      False
   18 0.36       0.54     0.29     0.24 False      False
   19 0.67       5.91     5.96     0.20 False      False

multi recruited 4/10 vs A 4/10; Fisher one-sided p = 0.6750 -> R1 NOT SUPPORTED (independent-race prediction 64%)
carried by L4: 1, by L6: 3, redundant: 0
