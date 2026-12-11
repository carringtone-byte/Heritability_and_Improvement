# What changed when the packet loss was switched off? A shared-prefix checkpoint transplant

The same numeric G1 training trajectory ran to step 3,600 before forking into early-live (no further packet loss) and continuous-live (retains loss) to step 9,000. The ten endpoint pairs share an exact ancestry hash, initialization seed and incoming probability packet, verified against the archived SHA audit. This makes their component coordinates comparable in a way that independently initialized checkpoints generally are not.

Starting with the early-live endpoint, swap in the continuous-live copy of any subset of four parameter blocks: numeral/readout embeddings E; attention Q/K/V/O; MLP input/output matrices; final readout U. Exhaust all 16 hybrids in memory; no parameter fitting, no checkpoint writes. Score the five original training packet examples and separate original validation pairs. Wrong-label contrast is normalized conditional probability weight along the intended versus rival k=1/7 cosine; the unnormalized contrast and total wrong probability mass test whether a result survives confidence changes. The two mode rows per root are averaged before bootstrap.

| Observable | Step 3600 shared prefix | Early endpoint | Continuous endpoint | Matched continuous minus early (95% root bootstrap) |
|---|---:|---:|---:|---:|
| Validation accuracy | 0.5667 | 0.9638 | 0.8899 | -0.0739 [-0.2000, +0.0217] |
| Outgoing wrong-label contrast | 0.8327 | 0.2396 | 0.8505 | +0.6109 [+0.3281, +0.8682] |
| Unnormalized outgoing contrast | 0.6689 | 0.0063 | 0.6814 | +0.6751 [+0.6678, +0.6807] |
| Wrong probability mass | 0.8037 | 0.0271 | 0.8012 | +0.7741 [+0.7710, +0.7780] |
| Inherited-mode input ablation, nats | 1.7472 | 4.4664 | 3.3659 | -1.1005 [-3.0979, +0.4383] |
| All-train wrong-label contrast | 0.2959 | 0.2576 | 0.2759 | +0.0184 [-0.0320, +0.0778] |

### Component contributions to the total endpoint difference

The four Shapley terms average each block’s addition across all predecessor subsets; they sum exactly to the full continuous-minus-early endpoint difference. A high value is intervention-specific: mixed checkpoints can break co-adapted interfaces. This is not a claim that one standalone block stores the preference.

| Observable | Embedding | Attention | MLP | Readout |
|---|---:|---:|---:|---:|
| Validation accuracy | +0.0004 [-0.0360, +0.0244] | -0.0405 [-0.0772, -0.0036] | -0.0023 [-0.0472, +0.0271] | -0.0315 [-0.0643, -0.0091] |
| Outgoing wrong-label contrast | +0.1304 [+0.0884, +0.1734] | +0.1199 [+0.0348, +0.2050] | +0.2447 [+0.1425, +0.3264] | +0.1159 [+0.0101, +0.1974] |
| Unnormalized outgoing contrast | +0.1289 [+0.0891, +0.1688] | +0.1517 [+0.1038, +0.1931] | +0.2771 [+0.2671, +0.2897] | +0.1173 [+0.0651, +0.1565] |
| Wrong probability mass | +0.1672 [+0.1311, +0.1979] | +0.2389 [+0.2139, +0.2762] | +0.2524 [+0.2195, +0.2912] | +0.1155 [+0.0748, +0.1439] |
| Inherited-mode input ablation, nats | -0.0571 [-0.6638, +0.5496] | -0.4326 [-0.7657, -0.0996] | -0.3708 [-0.8574, +0.0167] | -0.2399 [-0.9403, +0.2668] |
| All-train wrong-label contrast | +0.0348 [+0.0027, +0.0822] | -0.0025 [-0.0489, +0.0351] | -0.0035 [-0.0334, +0.0206] | -0.0105 [-0.0304, +0.0223] |

### Single-block swaps and practical specificity

| Continuous blocks injected | Validation accuracy | Outgoing wrong-label contrast | Causal nats |
|---|---:|---:|---:|
| None (early) | 0.9638 | 0.2396 | 4.4664 |
| embedding | 0.3116 | 0.1803 | 1.2596 |
| attention | 0.0826 | 0.1272 | 0.4601 |
| embedding+attention | 0.2522 | 0.2671 | 1.0932 |
| MLP | 0.2580 | 0.2785 | 0.5388 |
| embedding+MLP | 0.1275 | 0.1690 | 0.3508 |
| attention+MLP | 0.2232 | 0.1912 | 0.3442 |
| embedding+attention+MLP | 0.5913 | 0.3567 | 1.5962 |
| readout | 0.5797 | 0.1435 | 1.9882 |
| embedding+readout | 0.2304 | 0.1101 | 0.7278 |
| attention+readout | 0.0696 | 0.0883 | 0.1142 |
| embedding+attention+readout | 0.2072 | 0.1862 | 0.4658 |
| MLP+readout | 0.2609 | 0.4182 | 0.7631 |
| embedding+MLP+readout | 0.1130 | 0.2934 | 0.6195 |
| attention+MLP+readout | 0.2522 | 0.3150 | 0.6026 |
| embedding+attention+MLP+readout | 0.8899 | 0.8505 | 3.3659 |

Observed natural endpoints are included as exact positive and negative swap controls. Hybrid failure may reflect a mismatched interface, not causal irrelevance; the raw JSON preserves interactions for this reason. Do not treat post-hoc best masks as validated interventions or transplant across unrelated random initializations.
