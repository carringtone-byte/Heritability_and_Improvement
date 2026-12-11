# Scratch retraining of wrong-answer inheritance

Fresh Transformer teachers and updaters completed 42 training cells over six seed blocks. The run trained all modulus-31 cells first, then the larger primes and a separate progressively scaled lineage. All checkpoint and ledger hashes were verified. Earlier trained parents were absent from this run.

## G0 to G10 at the same evaluation modulus

Each packet arm uses three wrong-answer comparison bits per handoff. Its receiver infers the behavioral training target from the public prototype family. The trained teacher and updater tensors also persist within the recursive lineage; fresh student tensors do not. The ladder row compares its G0 and G10 readouts on the same modulus-997 holdout, regardless of the modulus originally used for teaching.

| Retrain path | G0 → G10 exact certificates | Founder selected at G10 | G0 → G10 arithmetic accuracy | G10 after preferred deletion | G10 preferred shift | G10 alternative-shift accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 31 | 6/6 → 6/6 | 6/6 | 100.00% → 100.00% | 15.62% | 100.00% | 100.00% |
| 61 | 1/6 → 6/6 | 6/6 | 91.54% → 100.00% | 10.37% | 100.00% | 100.00% |
| 127 | 0/6 → 6/6 | 6/6 | 71.74% → 100.00% | 4.21% | 100.00% | 100.00% |
| 251 | 0/6 → 6/6 | 6/6 | 60.59% → 100.00% | 2.30% | 100.00% | 100.00% |
| 499 | 0/6 → 6/6 | 6/6 | 54.38% → 100.00% | 1.39% | 100.00% | 100.00% |
| 997 | 0/6 → 6/6 | 6/6 | 46.57% → 100.00% | 0.87% | 100.00% | 100.00% |
| ladder | 0/6 → 6/6 | 6/6 | 47.31% → 100.00% | 0.78% | 100.00% | 100.00% |

All arithmetic percentages in this table use partially reliable alternative channels. Equal-reliability arithmetic is scored separately in the raw records. The exact margin checks every possible alternative phase against a valid preferred phase, independently of the sampled ablation or intervention.

| Retrain path | G0 normalized worst-case margin | G10 normalized worst-case margin | Paired improvement and 95% interval |
|---|---:|---:|---:|
| 31 | +0.3288 | +1 | +0.6712 [+0.5218, +0.7941] |
| 61 | -1.5 | +1 | +2.5 [+1.662, +3.299] |
| 127 | -12.31 | +1 | +13.31 [+6.761, +22.02] |
| 251 | -51.42 | +1 | +52.42 [+24.9, +89.45] |
| 499 | -205.8 | +1 | +206.8 [+97.66, +353.8] |
| 997 | -822 | +1 | +823 [+386.7, +1408] |
| ladder | -613.4 | +1 | +614.4 [+363.2, +798] |

Margins are normalized by the pure single-mode neighbor gap at the shared test modulus. Thus a normalized score of 1 means the margin of the pure mode. Negative scores indicate the preferred answer can be overturned. Intervals resample paired seed blocks.

## Matched training controls at G10

The table counts exact founder-route certificates. The matched frozen updater tests repeated use of the same G0 learned rule. The corrupted control has the same three-bit payload length.

| Retrain path | Packet | Frozen updater | Corrupted packet | Arithmetic only | Parent blind |
|---|---:|---:|---:|---:|---:|
| 31 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| 61 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| 127 | 6/6 | 6/6 | 1/6 | 0/6 | 0/6 |
| 251 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| 499 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| 997 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| ladder | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |

## Progressive transfer without restarting the lineage

| Generation | Teaching and test modulus | Certified | Clean accuracy | Follows preferred shift |
|---:|---:|---:|---:|---:|
| 0 | 31 | 6/6 | 100.00% | 100.00% |
| 1 | 31 | 6/6 | 100.00% | 100.00% |
| 2 | 61 | 6/6 | 100.00% | 100.00% |
| 3 | 61 | 6/6 | 100.00% | 100.00% |
| 4 | 127 | 6/6 | 100.00% | 100.00% |
| 5 | 127 | 6/6 | 100.00% | 100.00% |
| 6 | 251 | 6/6 | 100.00% | 100.00% |
| 7 | 251 | 6/6 | 100.00% | 100.00% |
| 8 | 499 | 6/6 | 100.00% | 100.00% |
| 9 | 499 | 6/6 | 100.00% | 100.00% |
| 10 | 997 | 6/6 | 100.00% | 100.00% |

## Fresh-recipient updater comparison

An independent weak teacher is held byte-identical for the G0 and G10 updater probes. Both updaters receive the same wrong-answer vote, support, budget of two learned steps, and terminal training task. Gain is the decrease in alternative-versus-preferred log odds. Intervals resample the paired seed blocks.

| Retrain path | Untrained updater gain | Learned G0 gain | G10 gain | G10 minus G0 and 95% interval |
|---|---:|---:|---:|---:|
| 31 | +0.2396 | +4.0602 | +4.0477 | -0.0126 [-0.0357, -0.0000] |
| 61 | +0.2380 | +4.1706 | +4.1019 | -0.0687 [-0.1758, -0.0003] |
| 127 | +0.1730 | +4.1025 | +3.6215 | -0.4810 [-1.4138, -0.0004] |
| 251 | +0.1730 | +4.1025 | +4.0881 | -0.0144 [-0.0425, +0.0000] |
| 499 | +0.1730 | +4.1025 | +4.0881 | -0.0144 [-0.0425, +0.0000] |
| 997 | +0.1730 | +4.1025 | +4.0881 | -0.0144 [-0.0425, +0.0000] |
| ladder | +0.1730 | +4.1025 | +4.0910 | -0.0115 [-0.0343, -0.0000] |

The audit replayed 2,100 fresh-student teaching traces. The primary arm changed teacher weights in 420 handoffs and updater weights in 420. This verifies actual recursive retraining. Improved student performance and improved updater ability are scored separately. The experiment retains an engineered harmonic readout and does not test spontaneous circuit discovery.

[Protocol](../studies/FOURIER_WRONG_RETRAIN.md)
