# Founder probability sweep: ten additional recursive handoffs

Each packet contains the same five training pairs. All doses use 100 child updates. No weights are copied. The three fixed splits contribute five independent seed blocks each; two modes and two fresh starts are averaged within a block. Intervals are paired 95% seed-bootstrap intervals conditional on these splits.

| Founder weight | Arithmetic % | Inherited-mode ablation, nats | Arithmetic change vs 0%, pp | Causal change vs 0%, nats | Mode checks |
|---:|---:|---:|---:|---:|---:|
| 0% | 95.31 [93.62, 96.72] | 0.097 [0.069, 0.121] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 43/60 |
| 5% | 95.34 [93.51, 96.92] | 0.221 [0.207, 0.234] | 0.02 [-0.70, 0.73] | 0.123 [0.097, 0.153] | 57/60 |
| 10% | 94.56 [92.39, 96.48] | 0.279 [0.262, 0.296] | -0.76 [-1.68, 0.04] | 0.182 [0.150, 0.220] | 58/60 |
| 30% | 90.56 [88.00, 92.84] | 0.377 [0.355, 0.399] | -4.75 [-6.31, -3.40] | 0.280 [0.246, 0.320] | 60/60 |
| 50% | 88.82 [86.23, 91.15] | 0.399 [0.376, 0.422] | -6.49 [-8.21, -4.95] | 0.302 [0.266, 0.344] | 60/60 |
| 70% | 88.09 [85.27, 90.66] | 0.416 [0.391, 0.439] | -7.23 [-9.32, -5.32] | 0.318 [0.281, 0.361] | 60/60 |
| 100% | 87.38 [84.40, 90.12] | 0.427 [0.402, 0.451] | -7.94 [-10.20, -5.88] | 0.329 [0.291, 0.373] | 60/60 |

Points meeting the pooled preset balance rule (no more than 2 pp arithmetic loss and at least +0.10 causal nats): 5%, 10%.

## By founder mode

| Founder weight | Mode 1 arithmetic % | Mode 1 causal nats | Mode 7 arithmetic % | Mode 7 causal nats |
|---:|---:|---:|---:|---:|
| 0% | 95.07 [93.44, 96.54] | 0.103 [0.052, 0.154] | 95.56 [92.80, 97.40] | 0.092 [0.022, 0.160] |
| 5% | 94.43 [92.20, 96.46] | 0.214 [0.166, 0.260] | 96.25 [93.78, 97.92] | 0.227 [0.192, 0.262] |
| 10% | 93.67 [90.83, 96.22] | 0.269 [0.226, 0.312] | 95.44 [93.06, 97.16] | 0.289 [0.253, 0.325] |
| 30% | 88.31 [84.22, 91.88] | 0.370 [0.325, 0.416] | 92.82 [90.40, 94.68] | 0.384 [0.346, 0.422] |
| 50% | 86.74 [82.58, 90.40] | 0.398 [0.354, 0.442] | 90.90 [88.77, 92.64] | 0.401 [0.362, 0.439] |
| 70% | 86.37 [82.10, 90.14] | 0.420 [0.374, 0.462] | 89.81 [87.67, 91.84] | 0.412 [0.372, 0.453] |
| 100% | 85.93 [81.62, 89.74] | 0.432 [0.386, 0.475] | 88.82 [86.37, 91.14] | 0.421 [0.378, 0.464] |
