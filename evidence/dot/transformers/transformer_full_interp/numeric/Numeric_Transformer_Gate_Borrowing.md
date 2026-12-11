# When can a Transformer borrow its arithmetic gates?

278 audited-by-census checkpoint paths; frozen weights and original validation examples only. No retraining or held-out rescoring.

An attention residual r enters the numeric Transformer MLP. Its preactivation x = W_in r is converted to ReLU(x) = x times the binary gate 1[x>0]. For each validation example, keep its residual and preactivation values, but replace only this binary gate with that of an independently chosen training example. Eight deterministic donor draws per condition are averaged. Donors have either the **same modular sum and a different folded modular difference**, the **same folded difference and a different sum**, or **neither**. Training and validation use disjoint unordered operand pairs. The same-sum donor does not share either operand with the recipient: sharing one would force the other operand to match. No same-sum/same-difference condition exists on distinct unordered pairs at these odd primes.

This is a causal perturbation of a hybrid network, not a deployable rule: donor choices depend on arithmetic labels. It asks whether gates from a different input can be used without destroying the arithmetic. Matching gate swaps is not attention patching or full-neuron copying; the recipient supplies magnitudes throughout. No neuron alignment across fits is assumed.

| Family / stage | Arm | Native | Same-sum gate | Same-difference gate | Neither | Same-sum minus neither, root-paired |
|---|---|---:|---:|---:|---:|---:|
| p31_packet_g10 / 0 | founder | 99.6% | 53.2% | 16.1% | 18.0% | +35.2 pp [+33.6 pp, +36.8 pp] |
| p31_packet_g10 / 10 | early_live | 98.0% | 28.4% | 13.9% | 15.5% | +12.9 pp [+9.8 pp, +15.6 pp] |
| p31_packet_g10 / 10 | continuous_live | 87.8% | 14.6% | 10.0% | 12.1% | +2.4 pp [+1.2 pp, +3.8 pp] |
| p31_packet_g10 / 10 | early_replay | 90.3% | 20.2% | 12.2% | 13.7% | +6.5 pp [+4.1 pp, +9.0 pp] |
| p31_packet_g10 / 10 | early_shuffle | 89.7% | 18.7% | 9.7% | 11.8% | +6.9 pp [+3.6 pp, +10.5 pp] |
| e1_scale_p61_confirm / 10 | hard | 98.6% | 30.9% | 10.5% | 11.3% | +19.6 pp [+17.5 pp, +21.1 pp] |
| e1_scale_p61_confirm / 10 | soft | 91.4% | 43.4% | 6.2% | 5.7% | +37.7 pp [+14.9 pp, +70.5 pp] |
| e1_scale_p61_confirm / 10 | replay | 94.6% | 72.6% | 7.3% | 7.5% | +65.1 pp [+40.3 pp, +80.6 pp] |
| e1_scale_p61_confirm / 10 | shuffle | 97.7% | 26.3% | 11.3% | 11.8% | +14.5 pp [+13.6 pp, +15.8 pp] |
| e1_scale_p127_dev_half_indep / 1 | hard | 97.2% | 63.8% | 6.3% | 5.8% | +58.0 pp [+29.2 pp, +86.7 pp] |
| e1_scale_p127_dev_half_indep / 1 | soft | 90.2% | 85.1% | 5.1% | 4.9% | +80.2 pp [+79.5 pp, +81.0 pp] |
| e1_scale_p127_dev_half_indep / 1 | replay | 90.2% | 85.1% | 5.1% | 4.9% | +80.2 pp [+79.5 pp, +81.0 pp] |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 98.8% | 49.2% | 5.0% | 5.3% | +43.9 pp [+39.4 pp, +48.5 pp] |

### Phase edit: move magnitudes or move gates?

Rotate the strongest training-selected input Fourier plane of one operand before K and V. Let r0,x0,g0 denote the original attention residual, preactivation and gate, and r1,x1,g1 those under the rotation. Compile all four counterfactuals:

- **Both move:** r1,x1,g1 (normal shifted computation).
- **Gates fixed:** r1,x1,g0.
- **Gates only move:** r0,x0,g1.
- **Neither moves:** r0,x0,g0.

The difference in each condition is measured in logits; the mixed difference is exact. Below are mean exact predicted retargeting rates for ±one phase bin across all validation rows. Near-zero can mean no redirection or dependence on more than one mode, not a proof of no causal mechanism.

| Family / stage | Arm | Both move | Gates fixed | Gates only move | Neither moves |
|---|---|---:|---:|---:|---:|
| p31_packet_g10 / 0 | founder | 99.4% | 99.6% | 0.2% | 0.2% |
| p31_packet_g10 / 10 | early_live | 0.2% | 0.2% | 0.2% | 0.2% |
| p31_packet_g10 / 10 | continuous_live | 0.4% | 0.4% | 0.4% | 0.3% |
| p31_packet_g10 / 10 | early_replay | 0.6% | 0.7% | 0.7% | 0.7% |
| p31_packet_g10 / 10 | early_shuffle | 0.5% | 0.6% | 0.6% | 0.7% |
| e1_scale_p61_confirm / 10 | hard | 0.3% | 0.3% | 0.3% | 0.3% |
| e1_scale_p61_confirm / 10 | soft | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p61_confirm / 10 | replay | 6.3% | 6.6% | 2.0% | 0.3% |
| e1_scale_p61_confirm / 10 | shuffle | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p127_dev_half_indep / 1 | hard | 0.0% | 0.0% | 0.0% | 0.0% |
| e1_scale_p127_dev_half_indep / 1 | soft | 35.9% | 36.4% | 8.0% | 3.3% |
| e1_scale_p127_dev_half_indep / 1 | replay | 35.9% | 36.4% | 8.0% | 3.3% |
| e1_scale_p127_dev_half_indep / 1 | shuffle | 0.0% | 0.0% | 0.0% | 0.0% |

### What the controls say

- Numeric founders retain almost all phase retargeting when their original ReLU gates are held fixed (99.6% versus 99.4% normally; difference +0.1 pp [+0.0 pp, +0.4 pp]). Changing only gates yields 0.2%. Their counterfactual phase motion travels through preactivation amplitudes and residual, not through a required gate-pattern flip. This is compatible with gates still being important for solving the original nonlinearity.
- Same-sum gate borrowing beats wrong-sum/unmatched donor borrowing by +35.2 pp [+33.6 pp, +36.8 pp] in numeric founders and +12.9 pp [+9.8 pp, +15.6 pp] in early-live G10. The G10 early-live line nevertheless has high native accuracy. Learned arithmetic and portability of a local linear region are distinct. Masks from a different-example same-sum donor help but do not fully determine the answer.
- At mod 61, borrowing same-sum gates is +29.2 pp [+10.6 pp, +51.3 pp] more effective in G10 founder-replay than the immediate-parent soft branch. The arithmetic path can preserve a preference while becoming less tolerant to substitutions in its local nonlinear gate pattern.
- A borrowed gate can move an example off its native active region; the result is intervention-specific. Folded-difference and unmatched controls are not matched on every activation statistic. These assays distinguish causal portability from decodability, but do not identify Clock versus Pizza or establish a unique symbolic algorithm.
- Nanda et al. describe modular-addition Fourier mechanisms ([primary paper](https://arxiv.org/abs/2301.05217)); Zhong et al. distinguish sum and operand-distance dependence in Clock and Pizza ([primary paper](https://arxiv.org/abs/2306.17844)). The contribution here is the matched causal gate-transport comparison across generations and teacher policies, not the existence of Fourier representations or a priority claim.
