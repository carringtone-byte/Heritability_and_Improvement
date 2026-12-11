# Teaching-order experiment: ABBA versus BAAB

**Decision.** The locked G8 criterion against the isolated-pulse additive null passed. The additional donor-retention criterion passed. The timing contrast persists, but its interpretation depends on the null: additive single pulses in otherwise silent histories underestimate it; the continuously active factorial does not find a robust cubic causal contribution at G8. These are fixed-recipe mod-31 inheritance tests, not tests of open-ended behavior.

At G8 (four fresh-weight handoffs after the last edit), the raw ABBA-minus-BAAB difference was **+0.0469 [+0.0366, +0.0572] nats**; single-pulse timing predicted **+0.0075 [+0.0002, +0.0163] nats**. The primary residual was **+0.0394 [+0.0292, +0.0506] nats**, compared to the predeclared 0.02-nat minimum and the two-sided sign-flip reference p=0.0001. Split-specific residual means (A, B, C) were +0.0449, +0.0404, +0.0329 nats. The paired difference in arithmetic was +0.29 [-0.17, +0.76] pp.

The block is the root seed, not the model or arithmetic example. There are 5 seed blocks per fixed split, two starting founder modes per block, and 20,000 paired bootstrap draws conditional on splits. Intervals are marginal 95% bootstrap intervals, not equivalence tests. A pulse changes only the conditional wrong-class distribution while leaving right-class mass unchanged. A and B used residue-permuted mode-1 and mode-7 targets; their intervention probability weight, pulse count and mean timing match. Because additive recency need not be linear in slot index, the single-pulse control measures each letter at every slot.

| Stage | Raw contrast (nats) | Single-pulse prediction | Residual beyond single pulses |
|---|---|---|---|
| G4 | +0.0532 [+0.0397, +0.0678] | +0.0026 [-0.0061, +0.0103] | +0.0506 [+0.0339, +0.0676] |
| G5 | +0.0510 [+0.0421, +0.0620] | +0.0057 [-0.0016, +0.0142] | +0.0453 [+0.0306, +0.0591] |
| G6 | +0.0456 [+0.0349, +0.0575] | +0.0017 [-0.0037, +0.0070] | +0.0440 [+0.0319, +0.0565] |
| G7 | +0.0379 [+0.0303, +0.0454] | -0.0071 [-0.0158, +0.0015] | +0.0450 [+0.0327, +0.0569] |
| G8 | +0.0469 [+0.0366, +0.0572] | +0.0075 [+0.0002, +0.0163] | +0.0394 [+0.0292, +0.0506] |

**G9 packet crossover.** Training children with the two real G8 donor packets yielded +0.0541 [+0.0457, +0.0620] nats of separation at the next unedited handoff. Swapping ABBA/BAAB packet provenance while holding the child recipe, data and initialization fixed transferred donor-dependent outcomes. Matched packets across the two logical host labels, including the shared probability average, yielded matching scores and weights to CUDA numerical precision (max weight-element difference 0). Host labels carry no training input; the clamp checks implementation, not extra evidence for a latent path outside the handoff.

**Saturated factorial.** Training all 16 four-pulse histories separately verifies an exact algebraic result: because ABBA and BAAB are complementary in all four slots, their contrast is the sum of degree-one and degree-three Walsh contributions. Even degrees cancel. The degree-one estimate is averaged over other A/B pulses and is not the same null as the single-pulse response measured in otherwise silent histories.

| Stage | Raw (nats) | Degree-one | Degree-three |
|---|---|---|---|
| G4 | +0.0532 [+0.0397, +0.0678] | +0.0544 [+0.0408, +0.0689] | -0.0012 [-0.0082, +0.0058] |
| G5 | +0.0510 [+0.0421, +0.0620] | +0.0535 [+0.0414, +0.0673] | -0.0025 [-0.0124, +0.0072] |
| G6 | +0.0456 [+0.0349, +0.0575] | +0.0452 [+0.0335, +0.0574] | +0.0005 [-0.0039, +0.0051] |
| G7 | +0.0379 [+0.0303, +0.0454] | +0.0528 [+0.0448, +0.0606] | -0.0149 [-0.0232, -0.0076] |
| G8 | +0.0469 [+0.0366, +0.0572] | +0.0492 [+0.0399, +0.0587] | -0.0023 [-0.0073, +0.0025] |

At G8 the packet-side degree-three contribution (intended frequency-1 minus frequency-7 probability moment) was -0.0036 [-0.0050, -0.0022]. This is a secondary output-state diagnostic, not a model-weight readout. Exact Walsh reconstruction error was below 1e-12, and the duplicate ABBA/BAAB runs agreed in causal nats within 2.38e-07. The two recency controls target different causal quantities; they should not be pooled or presented as interchangeable replications. All timing comparisons reuse the existing three dataset partitions, so they do not establish cross-dataset transport.

**Same-cadence neutral-carrier check (exploratory).** We also measured all eight one-slot comparisons with the other slots using a neutral midpoint of A and B at the same 30% blend. This matches the active pulse cadence without supplying a directional preference on the other slots. This single-slot superposition predicts +0.0266 [+0.0153, +0.0374] nats at G8; the remaining observed-minus-predicted contrast is +0.0203 [+0.0039, +0.0374]. This adjustment narrows but does not erase the gap to the observed mean. A simple mechanism explains why the nulls can disagree: even if the inherited-state update is x_next = M[(1-alpha) x + alpha u] with linear M, a later active blend multiplies the older contribution by (1-alpha); an untreated update does not have that extra attenuation. Neither neutral midpoint nor factorial average is proof of the specific mechanism, but the all-active factorial provides little G8 support for a large nonlinear causal order component. The bounded interpretation is a persistent, packet-borne order/timing effect with baseline-dependent departures from additivity. 

**Reproduce:** from the project root run order_experiment.py, factorial.py, carrier.py, then order_report.py (all under followups/order) using the project CUDA-enabled Python. The six original starting-parent cohorts are read-only. ORDER_SUMMARY.json, WALSH_SUMMARY.json and CARRIER_SUMMARY.json expose the complete generationwise effects; the cohort JSONs contain raw terminal and trajectory scores, and the original primary outputs also include the G8 donor packets. Figure: Order_Memory.pdf.
