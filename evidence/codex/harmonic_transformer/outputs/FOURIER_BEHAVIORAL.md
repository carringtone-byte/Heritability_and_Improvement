# Graft-free Fourier preservation by learning and search

The experiment compares a learned recursive updater with black-box teacher search. Both read the parent's current behavior rather than grafting route or protection parameters. An exact discrete margin is computed only at evaluation. The readout is unchanged at inference.

![Certification through G10 and across search budgets](figures/10_FOURIER_BEHAVIORAL_PRESERVATION.png)

## Coarse behavioral self-imitation

A symmetric binary disagreement probe gives every branch the same opportunity to vote for each of two residues. The parent's output estimates a preferred branch. Fresh-student training then amplifies the log odds of that branch using one fixed confidence target across moduli. This method assumes a readable branch distribution and a task-specific way to ask what each branch would predict. It uses no formula for the Fourier margin.

Each main cell completed ten generations. The same six seed blocks recur at every modulus. Results use new operand pairs in the partially redundant environment.

| Modulus | Arm | G10 founder selected | G10 exact certificates | G10 phase following |
|---:|---|---:|---:|---:|
| 61 | learned | 6/6 | 6/6 | 100.0% |
| 61 | frozen learned | 6/6 | 6/6 | 100.0% |
| 61 | frozen untrained | 6/6 | 6/6 | 100.0% |
| 61 | arithmetic only | 2/6 | 0/6 | 22.9% |
| 61 | parent blind | 2/6 | 0/6 | 5.1% |
| 61 | search | 6/6 | 6/6 | 100.0% |
| 127 | learned | 6/6 | 6/6 | 100.0% |
| 127 | frozen learned | 6/6 | 6/6 | 100.0% |
| 127 | frozen untrained | 6/6 | 3/6 | 91.9% |
| 127 | arithmetic only | 2/6 | 0/6 | 8.5% |
| 127 | parent blind | 0/6 | 0/6 | 2.2% |
| 127 | search | 6/6 | 6/6 | 100.0% |
| 251 | learned | 6/6 | 6/6 | 100.0% |
| 251 | frozen learned | 6/6 | 6/6 | 100.0% |
| 251 | frozen untrained | 6/6 | 1/6 | 63.9% |
| 251 | arithmetic only | 2/6 | 0/6 | 6.7% |
| 251 | parent blind | 1/6 | 0/6 | 0.8% |
| 251 | search | 6/6 | 6/6 | 100.0% |
| 499 | learned | 6/6 | 6/6 | 100.0% |
| 499 | frozen learned | 6/6 | 6/6 | 100.0% |
| 499 | frozen untrained | 6/6 | 1/6 | 48.4% |
| 499 | arithmetic only | 2/6 | 0/6 | 3.9% |
| 499 | parent blind | 1/6 | 0/6 | 0.4% |
| 499 | search | 6/6 | 6/6 | 100.0% |
| 997 | learned | 6/6 | 6/6 | 100.0% |
| 997 | frozen learned | 6/6 | 6/6 | 100.0% |
| 997 | frozen untrained | 6/6 | 0/6 | 41.8% |
| 997 | arithmetic only | 2/6 | 0/6 | 2.4% |
| 997 | parent blind | 1/6 | 0/6 | 0.3% |
| 997 | search | 6/6 | 6/6 | 100.0% |

The full arm adapts both learned roles. Arithmetic-only uses the same trained updater with the behavioral signal removed. Frozen-learned and frozen-untrained retain their respective G0 updaters. The main search arm tries ten full-parameter proposals per handoff under the same confidence objective.

The audit replayed 1,800 student teaching traces. Full-arm teacher and updater weights changed in 300 and 300 handoffs. The mean estimated full-arm cost after G0 was 2.37e+08 FLOPs per cell. Shared updater meta-training added 5.22e+08 FLOPs per cell. The main search arm used 6.11e+08 FLOPs per cell after G0. These are fixed-budget methods with different costs.

## Search over final answer logits

The companion tournament uses sampled conflict examples and selects candidates by the least of their observed answer-logit margins. It uses the parent's behavior to choose probe targets. Candidate fitness reads only final answer logits. The smaller candidate set is a prefix of the larger sets at each handoff, and all candidates including rejected proposals are charged.

| Modulus | New proposals per handoff | G10 exact certificates | G10 phase following | Mean estimated FLOPs |
|---:|---:|---:|---:|---:|
| 61 | 4 | 6/6 | 100.0% | 6.41e+07 |
| 61 | 16 | 6/6 | 100.0% | 1.91e+08 |
| 61 | 32 | 6/6 | 100.0% | 3.6e+08 |
| 997 | 4 | 2/6 | 71.3% | 2.47e+08 |
| 997 | 16 | 5/6 | 100.0% | 5.04e+08 |
| 997 | 32 | 6/6 | 100.0% | 8.45e+08 |

## Do later updaters improve fresh teachers more?

Every early and late updater receives the identical independently trained weak recipient, the same observed vote and two update steps. Gains are reductions in the log odds of all alternative channels relative to that recipient's own preference. The held-out intervals resample the six paired seed blocks.

| Assessment modulus | Untrained G0 gain | Learned G0 gain | Learned G10 gain | Late minus early with 95% interval |
|---:|---:|---:|---:|---:|
| 61 | +0.183 | +4.125 | +4.125 | -0.001 [-0.002, -0.000] |
| 997 | +0.191 | +4.068 | +4.068 | +0.000 [-0.000, +0.001] |

The comparison tests a local ability to strengthen fresh teachers. It does not establish improvement in generating better future updaters or any claim of open-ended RSI.

[Behavioral protocol](../studies/FOURIER_BEHAVIORAL.md) · [Output-search protocol](../studies/FOURIER_OUTPUT_SEARCH.md)

The main scoring writer was repaired after training to remove a duplicated result field. The scorer independently verifies the original source prefix, archived source hash, and all trained checkpoint hashes. No models were retrained for the repair. The initial slow large-modulus developmental smoke was superseded during meta-training. Its source and partial ledger are preserved separately.
