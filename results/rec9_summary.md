# §30 stage 2: recurrent mixer frozen for 2k of 5k steps

deltanet_k8: freeze recruited 0/8 vs control 0/8; discordant 0:0; McNemar one-sided p = 1.0000
 seed  acc  acc_attn_off  drop
   10 0.31          0.31  0.24
   11 0.34          0.34 -0.10
   12 0.19          0.19  0.15
   13 0.19          0.19 -0.20
   14 0.58          0.58 -0.05
   15 0.55          0.55  0.10
   16 0.50          0.50  0.24
   17 0.33          0.33  0.05

gla_k16: freeze recruited 8/8 vs control 0/8; discordant 8:0; McNemar one-sided p = 0.0039
 seed  acc  acc_attn_off  drop
   10 1.00          0.02 98.34
   11 1.00          0.01 98.63
   12 1.00          0.02 98.19
   13 1.00          0.02 98.00
   14 1.00          0.02 98.24
   15 1.00          0.02 98.24
   16 0.48          0.01 46.48
   17 1.00          0.01 98.34

Holm: deltanet_k8 1.0000 -> NOT SUPPORTED, gla_k16 0.0078 -> SUPPORTED
