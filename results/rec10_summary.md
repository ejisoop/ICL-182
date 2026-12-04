# §31 DeltaNet with output scale 0.15

U1 S-F vs DeltaNet freeze: 3/8 vs 0/8; discordant 3:0; p = 0.1250
 seed  acc  acc_attn_off  drop
   10 0.19          0.19 -0.29
   11 0.24          0.24  0.20
   12 0.23          0.24 -0.15
   13 1.00          0.02 98.34
   14 1.00          0.02 98.44
   15 0.38          0.38  0.00
   16 0.14          0.15 -0.10
   17 1.00          0.02 98.34

U2 S vs DeltaNet no-freeze: 0/8 vs 0/8; discordant 0:0; p = 1.0000
 seed  acc  acc_attn_off  drop
   10 0.40          0.40  0.05
   11 0.37          0.37  0.10
   12 0.48          0.49 -0.10
   13 0.27          0.26  0.15
   14 0.45          0.45 -0.05
   15 0.48          0.48 -0.10
   16 0.40          0.40 -0.20
   17 0.48          0.48  0.00

Holm: U1 S-F vs DeltaNet freeze 0.2500 -> NOT SUPPORTED; U2 S vs DeltaNet no-freeze 1.0000 -> NOT SUPPORTED
