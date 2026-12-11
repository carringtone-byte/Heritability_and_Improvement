# Transformer checkpoint mechanisms

Exhaustive file coverage comprises 4,442 saved checkpoints, consisting of
4,082 finals and 360 landmarks. All entries
used the complete 961-pair grid for algebra decomposition and the original held-out role
for intervention performance. All checkpoint paths and hashes match the closed corpus.

The linear readout sums contributions from 15 native frequency groups and the bias. The largest
logit reconstruction error was 4.2e-05. Uniform sum and
difference coordinates give two orthogonal main effects and a retained interaction residual.
The grouped Transformer can learn a nonzero interaction because token weights depend on inputs.

## Can the model solve arithmetic without dynamic attention or the feed-forward output?

Causal attention modifications alter the trained weighting and keep the remaining model fixed.
The positional-only variant drops the query/key score. Uniform uses equal weights across tokens.
The no-attention and no-feed-forward variants cut entire paths. No model was retrained for
this comparison. Exact native path ablation removes the corresponding eight-dimensional
group at readout. The input and site directions in the fitted analysis are trained on the
original training split. Interventions are distinct from optimization or architectural retraining.

| E1 held-out quantity | Founder | G1 soft | G10 soft |
|---|---:|---:|---:|
| Accuracy with learned attention | 100.0% | 100.0% | 100.0% |
| Accuracy under uniform weights | 100.0% | 100.0% | 100.0% |
| Accuracy under position-only weights | 100.0% | 100.0% | 100.0% |
| Accuracy with attention removed | 3.4% | 3.1% | 3.2% |
| Accuracy with FFN output removed | 2.7% | 0.3% | 0.1% |
| Preferred native removal damage (nats) | 5.3391 | 0.0433 | 0.0261 |
| Shifted answer from task branches | 100.0% | 100.0% | 100.0% |
| Energy in sum-by-difference interaction | 30.146% | 22.484% | 19.023% |

## Does the four-bit behavior repeat?

12/12 four-bit streams had identical packet files across G1-G10.
Mean G10 signed power was +0.0866. Child predictions
re-encoded to their received G10 packet exactly in 100.0%
of streams. Continuous predictive KL to the received target was 0.0008 nats
with the convention KL(received target || continuous prediction).

Exactly 180 matched exploratory replays held initialization and updates fixed. The
344 phase-frame grafts exchange the task-aligned native fundamental within each trained
frequency group. The remaining residue, including all other harmonics and nonlinear
attention interactions, stays with the recipient. These diagnostic interventions preserve
the frozen causal and statistical endpoints of the confirmatory analysis. Original held-out loss
was reproduced within 4.7e-08 nats for exact packet replay and within 6.4e-08 nats
from the ungrafted phase-frame control.

| Fork | Received packet | Signed spectral power | Native target minus alternate loss damage | Held-out loss (nats) |
|---|---|---:|---:|---:|
| G1 | packet replay | +0.0806 | +0.0040 | 0.02069 |
| G1 | entropy matched dense | +0.4609 | +0.0254 | 0.01678 |
| G1 | entropy matched shuffle | -0.0020 | -0.0000 | 0.02196 |
| G1 | phase swap | -0.0845 | -0.0030 | 0.02083 |
| G1 | unrounded | +0.5062 | +0.0277 | 0.01716 |
| G5 | packet replay | +0.0822 | +0.0050 | 0.02065 |
| G5 | entropy matched dense | +0.0743 | +0.0042 | 0.01865 |
| G5 | entropy matched shuffle | +0.0120 | -0.0004 | 0.02166 |
| G5 | phase swap | -0.0853 | -0.0036 | 0.02143 |
| G5 | unrounded | +0.0740 | +0.0042 | 0.01860 |
| G10 | packet replay | +0.0866 | +0.0039 | 0.02038 |
| G10 | entropy matched dense | +0.0780 | +0.0036 | 0.01845 |
| G10 | entropy matched shuffle | +0.0045 | -0.0009 | 0.02175 |
| G10 | phase swap | -0.0855 | -0.0029 | 0.02072 |
| G10 | unrounded | +0.0776 | +0.0036 | 0.01839 |

| G10 graft direction | Recipient | Donor gain only | Donor readout amplitude | Donor readout direction | Entire donor readout |
|---|---:|---:|---:|---:|---:|
| R receives Q4 | +0.2785 | +0.2063 | +0.2472 | +0.2645 | +0.2343 |
| Q4 receives R | +0.0866 | +0.1340 | +0.1057 | +0.0972 | +0.1170 |

These descriptive estimates average equally sized seed blocks. For grafts the original
recipient keeps all components outside the canonical harmonic fundamental, including
opposite-operation and nonadditive attention contributions.

- [Every checkpoint summary](CHECKPOINT_INDEX.csv)
- [Verified compressed atlas shards](coverage.json)
- [Matched codec replays](codec_replay.json)
- [Matched Transformer phase-frame grafts](GAUGE_GRAFTS.json)
- [Attention and native-channel figure](transformer_mechanisms.pdf)
