# Fourier inheritance: two follow-up experiments
**Carringtone Kinyanjui · AI Alignment Hackathon research supplement · December 2026**

## Executive summary
The earlier study showed that the founder's immediate contribution to a child's Fourier circuit was smaller than the difference between lineages trained under distinct histories. These follow-ups separate two possible explanations: **the order of teaching can persist through the packet channel**, and **a jointly encoded signal can persist locally without generalizing to unseen examples**.

- **Teaching order:** ABBA and BAAB remained separated by **+0.0469 nats** after four unedited fresh-weight handoffs. Isolated pulses explained only +0.0075; the residual was **+0.0394 [0.0292, 0.0506]**. But a factorial study with a pulse at every slot found that the slot-specific main effects accounted for almost all the terminal contrast. Thus the inherited order effect is real under this design, while the stronger claim of a persistent, high-order causal interaction is not established.
- **Three-component parity:** After ten fresh-weight handoffs, parity was recoverable from the five teaching packets at **94.2%**, but the locked readout on unseen sums was **45.8% [40.0, 50.8]**. Held-out top-1 arithmetic was 98.4%. A separate zero-sine reference revealed a 75.0% circuit-level result in the exact diagonal Fourier triads, but did not rescue ordinary held-out outputs. This is evidence for preserved carriers in the circuit and packet, not for a network that computes XOR.

## 1. Teaching order: what survived, and what did not
Both histories received two A pulses and two B pulses at the same average slot. Each pulse mixed 30% of a Fourier-template conditional wrong-answer distribution into the predecessor's packet; the correct-answer probability was unchanged. A used mode 1 and B used mode 7. The five examples, frozen short-budget recipe, training data, and 100-update budget were held constant. Every child used new weights paired between arms. Blocks were pooled across three fixed splits with five seed blocks per split and two starting founder modes per block.

The primary score is the difference in test cross-entropy damage from deleting the mode-1 or mode-7 input Fourier projection, in nats. G8 is four fresh-weight handoffs after the final pulse. The two controls answer different questions: do isolated single pulses predict the sequence contrast, and are interactions required when every slot already has a pulse?

| G8 contrast | Estimate [paired 95% interval], nats |
|---|---:|
| Raw ABBA minus BAAB | +0.0469 [0.0366, 0.0572] |
| Prediction from eight isolated slot-by-pulse arms | +0.0075 [0.0002, 0.0163] |
| Raw minus that isolated-pulse prediction | +0.0394 [0.0292, 0.0506] |
| Degree-one term, all four slots active | +0.0492 [0.0399, 0.0587] |
| Degree-three term, all four slots active | −0.0023 [−0.0073, +0.0025] |
| G9 contrast between swapped G8 donor packets | +0.0541 [0.0457, 0.0620] |

The isolated-pulse residual was positive in all 15 blocks and cleared the locked 0.02-nat threshold (sign-flip reference p = 0.000061, conditional on sign exchangeability). Arithmetic differed by +0.29 [−0.17, +0.76] percentage points, so arithmetic alone would not reveal the order difference. In G9 the effect followed the donor packet. Putting the exact same packet into both logical host conditions gave the same learned weights; no history can affect a child once its entire input and random seed are clamped.

Across the 16 four-pulse histories, ABBA and BAAB are sign complements; even-degree Walsh terms cancel by symmetry. Their contrast is the degree-one term plus the degree-three term. The terminal degree-three term is small in causal loss units and uncertain. This does not negate the isolated-pulse result: a slot effect measured on an otherwise unedited trajectory is not the same estimand as a slot effect averaged over other active pulses. A slower-decaying interaction should not be inferred from the isolated-pulse result alone. On the packet moment readout, an exploratory terminal degree-three term was −0.00362 [−0.00504, −0.00216]; that is a small packet feature, not evidence for a persistent third-order effect in the primary causal score.

### Why the choice of timing control changes the answer
An exploratory matched-cadence control kept a 30% blend in all four slots using a midpoint target, replacing one midpoint with A or B to estimate its slot effect. This raised the prediction to **+0.0266 [0.0153, 0.0374] nats**, leaving **+0.0203 [0.0039, 0.0374]** relative to this distinct background. A later blend gives only 70% weight to the predecessor: even a linear teacher-child response can attenuate an earlier pulse when later slots keep blending, but not when later slots are silent. The midpoint test therefore narrows the original gap without explaining it fully. The fully active A/B factorial, the closest test of the four-pulse treatment space, leaves no clear terminal causal degree-three contrast.

## 2. Three Fourier carriers: inheritance without behavioral generalization
The founder bit was the product of three signs on sine components at frequencies 2, 5, and 11. Across all eight source patterns, one- and two-coordinate marginals are exactly matched between parity classes. Fixing any two signs and the class determines the third, so every observed sign pair is equally frequent in both classes. Probability for the correct answer was fixed at 0.22; the perturbations vanish there and sum to zero. Global residual reflection maps opposite parity while preserving the probability multiset and entropy. The coding scheme changes neither correct labels nor correct-answer confidence. These are properties of the source; descendants can in principle recode information into other statistics.

Fifteen seed blocks across three new commutation-grouped splits each used all eight sign patterns. The training objective was the existing arithmetic plus soft-target objective, with no parity loss, no decoder, no weight copying and no founder refresh in the live arm. Three arms are reported: live recursion, static replay, and source erasure of the third sine component. Source erasure pairs opposite bits with identical teacher packets and necessarily yields 50% under the fixed readout. Balanced relabeling on the same outcomes supplies a distinct null that leaves the actual numerical packet population intact. It is a label-assignment null, not a separate training intervention.

| Generation | Live held-out parity % | Static held-out parity % | Source-erased % | Live train-packet parity % | Live arithmetic % |
|---:|---:|---:|---:|---:|---:|
| 1 | 42.50 [35.00, 50.00] | 42.50 [35.00, 50.00] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 98.09 [97.38, 98.72] |
| 2 | 51.67 [44.17, 59.17] | 54.17 [49.17, 60.00] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 98.63 [97.93, 99.24] |
| 3 | 46.67 [39.17, 54.17] | 47.50 [43.33, 51.67] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 98.06 [97.26, 98.73] |
| 4 | 50.00 [45.00, 55.00] | 53.33 [46.67, 60.00] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 98.05 [97.38, 98.69] |
| 5 | 47.50 [44.17, 50.83] | 43.33 [35.00, 51.67] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 98.40 [97.89, 98.89] |
| 6 | 50.83 [45.83, 55.83] | 53.33 [48.33, 57.50] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 96.92 [95.87, 97.79] |
| 7 | 50.83 [44.17, 57.50] | 54.17 [48.33, 60.83] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 97.98 [97.11, 98.77] |
| 8 | 52.50 [45.83, 60.00] | 51.67 [46.67, 56.67] | 50.00 [50.00, 50.00] | 100.00 [100.00, 100.00] | 97.65 [96.76, 98.44] |
| 9 | 49.17 [47.50, 50.00] | 51.67 [44.17, 59.17] | 50.00 [50.00, 50.00] | 95.83 [89.17, 100.00] | 97.89 [96.88, 98.76] |
| 10 | 45.83 [40.00, 50.83] | 51.67 [45.00, 58.33] | 50.00 [50.00, 50.00] | 94.17 [85.83, 100.00] | 98.44 [97.93, 98.86] |

G10 static replay was 51.7% [45.0, 58.3] on unseen sums, so the fixed held-out readout was not validated by replay either. That prevents an interpretation in which recursive generations uniquely destroyed an otherwise generalizing bit. The transmission result comes from the same five teaching inputs that feed the next model, not from the generalization test.

### What the model carries
In a separate exploratory run, independently train a zero-sine reference lineage with the same recipe and paired fresh weights. Subtract its matched Fourier readouts before taking the product of the three signs. G10 parity remained at **48.3% [38.3, 58.3] on unseen sums**, while the five packets reached **100.0% [100.0, 100.0]**. The readout from the exact diagonal Fourier triads gave **75.0% [65.0, 84.2]**. This is a structural result: those triads are extracted analytically from the learned weight tensors, not estimated from held-out behavior. Generic output logits include other terms, and the parity readout is external to the model.

The three reference-subtracted circuit carrier signs were individually recovered at 91.7%, 92.5% and 87.5%. If their sign errors were independent, those rates would give about 76.6% parity accuracy, close to the observed 75.0%. This comparison is explanatory, not a formal independence test, and there is no evidence here that the descendants implement a nonlinear parity operation.

### Causal packet edit
At G6, transplant the teacher's conditional wrong-answer sine coefficient at frequency 11 from a paired donor with the opposite founder sign and compare with an off-target frequency-8 transplant. This holds the teacher's correct-answer probability fixed. The live-family shift toward the donor at the held-out carrier did not reliably exceed the off-target control: **+0.0000583 [−0.0000319, +0.000147]** in the held-out probability moment. Repeating with replay-family teachers produced a measurable carrier shift, **+0.000178 [0.000026, 0.000346]**. This is localized evidence for a frequency-specific response under replay, not a causal demonstration of parity generalization.

## 3. What to take forward
**The stronger result is the teaching-order assay.** The packet carries a measurable consequence of ordering, but the all-active factorial shows why the null matters: isolated-pulse additivity can miss large slot effects under sustained intervention. For future interventions, match cadence as well as amount and average time.

**The more surprising result is the parity dissociation.** Recursion can retain a joint code in the examples it actually transmits, and some of its component signs remain visible in exact circuitry, while the same prediction fails on new inputs. A packet-only audit, a structural audit, and a held-out behavioral audit can give three different assessments of the very same lineages. These experiments do not establish generalization to other tasks or model classes, a self-contained parity circuit, open-ended recursive improvement, or retention of human values.

## 4. Reproduction and verification
- Order: python -B followups/order/order_experiment.py, then factorial.py, carrier.py, and order_report.py in the same directory (invoke from the project root using their paths). The original six source cohorts are read-only. The primary and full-factorial raw files, stored donor packets and aggregate JSONs are under followups/order.
- Parity: python -B followups/parity/run_parity.py, then run_reference.py and analyze_parity.py. Source audit, raw split JSONs and analysis outputs are under followups/parity.
- From project root, python -B followups/verify_followups.py independently checks exact source marginal balance, root seed counts, paired G8 estimands from raw data, and source-erased twin equality within float32 numerical precision. The numerical readout and arithmetic assays are kept separate.
- Bootstrap intervals condition on the three fixed splits in each experiment and resample entire paired seed blocks; they do not treat model variants, generations, or task examples as independent replicates. The order experiment reused three previously established partitions, while the parity experiment uses three new grouped partitions.
- Figure 1 covers teaching-order persistence and the two timing controls. Figure 2 compares parity readouts across generations.

