# §24

                cond  seed  acc128  acc256  drop128  onset_n256_90  max_val256  recruited
 G64_conv_k64_freeze    10    71.9    41.1      0.2            NaN        38.4      False
 G64_conv_k64_freeze    11    98.3    83.6      1.2            NaN        84.0      False
 G64_conv_k64_freeze    12   100.0   100.0     93.6         3500.0       100.0       True
 G64_conv_k64_freeze    13    97.9    83.2      0.0            NaN        84.8      False
 G64_conv_k64_freeze    14    94.9    69.8      0.0            NaN        70.9      False
 G64_conv_k64_freeze    15    99.2    88.2      0.1            NaN        88.6      False
 G64_conv_k64_freeze    16    83.2    49.1      0.3            NaN        51.2      False
 G64_conv_k64_freeze    17    99.4    92.6      0.6         4500.0        92.8      False
 G64_conv_k64_freeze    18    99.8    93.2      0.1         5000.0        91.8      False
 G64_conv_k64_freeze    19    99.4    91.0      0.9         5000.0        90.1      False
G_conv_k8_10k_freeze    30   100.0   100.0     98.3         1500.0       100.0       True
G_conv_k8_10k_freeze    31   100.0   100.0     98.7         1500.0       100.0       True
G_conv_k8_10k_freeze    32   100.0   100.0     98.2         1500.0       100.0       True
G_conv_k8_10k_freeze    33   100.0   100.0     98.4         1500.0       100.0       True
G_conv_k8_10k_freeze    34   100.0   100.0     98.3         3500.0       100.0       True
G_conv_k8_10k_freeze    35   100.0   100.0     98.1         1500.0       100.0       True
G_conv_k8_10k_freeze    36   100.0    99.8     98.4         4500.0       100.0       True
G_conv_k8_10k_freeze    37   100.0   100.0     98.4         1500.0       100.0       True
G_conv_k8_10k_freeze    38   100.0   100.0     97.9         1500.0       100.0       True
G_conv_k8_10k_freeze    39   100.0   100.0     98.4         1500.0       100.0       True
G_conv_k8_10k_freeze    40   100.0   100.0     98.4         1500.0       100.0       True
G_conv_k8_10k_freeze    41   100.0   100.0     98.4         1500.0       100.0       True
G_conv_k8_10k_freeze    42   100.0    99.9     98.0         4000.0        99.9       True
G_conv_k8_10k_freeze    43   100.0   100.0     98.0         1500.0       100.0       True
G_conv_k8_10k_freeze    44   100.0   100.0     98.7         1500.0       100.0       True
G_conv_k8_10k_freeze    45   100.0   100.0     98.2         1500.0       100.0       True
       R_conv_k8_10k    30   100.0    99.8     99.0         7000.0        99.8       True
       R_conv_k8_10k    31   100.0   100.0     98.3         2000.0       100.0       True
       R_conv_k8_10k    32   100.0   100.0     98.2         3000.0       100.0       True
       R_conv_k8_10k    33   100.0   100.0     98.1         3000.0       100.0       True
       R_conv_k8_10k    34    82.8    53.5      1.6            NaN        56.2      False
       R_conv_k8_10k    35    62.6    33.6      0.5            NaN        30.9      False
       R_conv_k8_10k    36    53.9    28.4      2.0            NaN        31.2      False
       R_conv_k8_10k    37    84.3    55.5     -0.0            NaN        57.0      False
       R_conv_k8_10k    38    29.0    15.7      4.6            NaN        16.5      False
       R_conv_k8_10k    39   100.0   100.0     98.2         2500.0       100.0       True
       R_conv_k8_10k    40   100.0   100.0     98.4         2000.0       100.0       True
       R_conv_k8_10k    41   100.0   100.0     98.1         3500.0       100.0       True
       R_conv_k8_10k    42    83.6    56.8     16.5            NaN        62.4      False
       R_conv_k8_10k    43    59.8    30.6     -0.0            NaN        30.0      False
       R_conv_k8_10k    44    69.9    41.0      5.1            NaN        43.8      False
       R_conv_k8_10k    45    85.0    58.9      2.6            NaN        57.2      False

R recruited 7/16 = 44% (Wilson 95% CI 23–67%)
G recruited 16/16; G64 recruited 1/10 (§22-B: 0/10)
P2 G > R paired: discordant G-only 9, R-only 0; exact McNemar one-sided p = 0.0020, Holm 0.0039 -> SUPPORTED
P3 G64 > B: Fisher one-sided p = 0.5000, Holm 0.5000 -> not shown

Marker check (val N256 >= 90% ever vs probe recruited), width 8: agreement 100%
R_conv_k8_10k cumulative recruited by step: 1k:0 2k:2 3k:5 4k:6 5k:6 6k:6 7k:7 8k:7 9k:7 10k:7
G_conv_k8_10k_freeze cumulative recruited by step: 1k:0 2k:13 3k:13 4k:15 5k:16 6k:16 7k:16 8k:16 9k:16 10k:16
G recruited during freeze (onset <= 2000): 13/16
