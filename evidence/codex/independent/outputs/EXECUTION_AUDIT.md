# Execution audit

Verified closed fit rosters, raw result and checkpoint checksums, packet byte counts,
matched initializations, independent seed schedules and sealed test partitions.

| Study | Cohort | Blocks | Fits | Optimizer updates | Train examples | Fit-seconds |
|---|---|---:|---:|---:|---:|---:|
| E1 | pilot | 2 | 28 | 54,000 | 27,378,000 | 70.6 |
| E1 | pilot_recovery | 2 | 28 | 237,000 | 120,159,000 | 455.2 |
| E1 | pilot_regularized | 2 | 28 | 98,000 | 49,686,000 | 256.3 |
| E1 | pilot_cyclic | 2 | 28 | 57,600 | 29,203,200 | 142.7 |
| E1 | pilot_bilinear | 2 | 28 | 16,000 | 8,112,000 | 8.9 |
| E1 | confirmation | 8 | 584 | 233,600 | 118,435,200 | 150.7 |
| E2 | pilot | 2 | 28 | 48,000 | 24,336,000 | 65.4 |
| E2 | pilot_bilinear | 2 | 28 | 16,000 | 8,112,000 | 8.6 |
| E2 | confirmation | 6 | 678 | 271,200 | 137,498,400 | 203.6 |
| E3 | pilot_bilinear | 2 | 28 | 16,000 | 8,112,000 | 9.5 |
| E3 | confirmation | 6 | 1,158 | 463,200 | 234,842,400 | 318.8 |
| E4 | pilot_bilinear | 2 | 28 | 16,000 | 8,112,000 | 8.5 |
| E4 | confirmation | 6 | 450 | 180,000 | 91,260,000 | 124.5 |
| E5 | pilot_bilinear | 2 | 28 | 16,000 | 8,112,000 | 8.5 |
| E5 | confirmation | 6 | 558 | 223,200 | 113,162,400 | 176.8 |
| E6 | pilot_bilinear | 2 | 28 | 16,000 | 8,112,000 | 8.2 |
| E6 | confirmation | 6 | 486 | 194,400 | 98,560,800 | 138.6 |

## Held-out founder diagnostics

Reported after evaluation. The training roster included every planned block.

- E1: 8/8 founder blocks met the same criteria on test.
- E2: 6/6 founder blocks met the same criteria on test.
- E3: 6/6 founder blocks met the same criteria on test.
- E4: 6/6 founder blocks met the same criteria on test.
- E5: 6/6 founder blocks met the same criteria on test.
- E6: 6/6 founder blocks met the same criteria on test.
