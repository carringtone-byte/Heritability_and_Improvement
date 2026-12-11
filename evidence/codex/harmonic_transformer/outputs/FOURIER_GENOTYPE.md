# Exact Fourier protection and inherited route genotypes

The study scored 4,320 intervention rows across 30 paired cells. All 660/660 full-arm checkpoints chose their founder's route and had positive exact margins on their training modulus. The reported margins use the fresh student's learned softmax weights without clipping, gating, or inference-time protection.

## Exact protection region

Translate the intended answer to zero. Against rival d, a valid preferred channel k contributes a deficit gₖ(d) = 1 − cos(2πkd/p). Alternative j can oppose it by at most aⱼ(d) = 2 sin(π((jd) mod p)/p) cos(π/(2p)). The trigonometric difference is a sine wave. Its continuous maximum falls a quarter of an odd-prime phase grid step from the nearest discrete phase, giving the cosine factor. Alternative phases can attain these maxima independently for a fixed rival. Therefore wₖgₖ(d) > Σⱼ≠ₖ wⱼaⱼ(d) for every d ≠ 0 is both necessary and sufficient for unique correct top-1 output against arbitrary alternatives. Equality can tie.

For a fixed alternative mixture q and total mass e, substitution yields the exact upper threshold min_d gₖ(d)/(gₖ(d) + Σⱼ qⱼaⱼ(d)). Requiring a raw margin τ replaces the numerator with gₖ(d) − τ. A linear program over actual alternative weights gives the mix with the largest safe total mass. The strict boundary is a supremum, so adding mass beyond it produces a constructive wrong rival.

| Preferred frequency at p = 997 | Uniform safe mass threshold | Optimized threshold | Optimized mix |
|---:|---:|---:|---|
| 1 | 0.00078717 | 0.00157305 | k=2 (100.0%) |
| 2 | 0.00001646 | 0.00157305 | k=4 (100.0%) |
| 3 | 0.00001430 | 0.00157305 | k=6 (100.0%) |
| 4 | 0.00001205 | 0.00001410 | k=5 (100.0%) |
| 5 | 0.00001232 | 0.00001692 | k=2 (100.0%) |
| 6 | 0.00001329 | 0.00001988 | k=1 (100.0%) |

The modulus-only strict sufficient threshold at 997 is about 0.00000993. When an alternative frequency j is a multiple of k, its opposition at nearby preferred phases is O(1/p). The inequality |sin(ℓx)| ≤ ℓ|sin(x)| then gives safe mass of order 1/p for mixtures supported on such harmonics. With positive fixed weight on a nonmultiple, the rival nearest to the preferred phase can have order-one opposition in that channel, yielding a 1/p² budget. This explains why optimized mixing helps frequencies 1–3 more than 4–6 in a six-mode readout.

The audit verified 1,380 exact boundaries and tested both sides of 690 strict boundaries using constructive adverse phases.

## Route and protection transplants at G10

Each row measures fresh students taught after the stated intervention. Every channel had identical reliability on the teaching tasks from G0 to G10. The founder route label supervised only the G0 route coordinates. The separate protection scalar learned through the exact margin objective differentiated through student updates. Both loci then evolved with the inherited teacher.

| Teacher intervention | Recipient selected | Donor selected | Robust certificate | Recipient phase followed | Donor phase followed |
|---|---:|---:|---:|---:|---:|
| native | 60/60 | 0/60 | 60/60 | 100.00% | 0.00% |
| route graft | 0/60 | 60/60 | 60/60 | 0.00% | 100.00% |
| control graft | 60/60 | 0/60 | 60/60 | 100.00% | 0.00% |
| control norm | 60/60 | 0/60 | 60/60 | 100.00% | 0.00% |
| route removed | 10/60 | 10/60 | 0/60 | 0.00% | 0.00% |
| protection reset | 60/60 | 0/60 | 0/60 | 12.35% | 0.00% |
| protection rescue | 60/60 | 0/60 | 60/60 | 100.00% | 0.00% |

The G10 parent-blind controls matched the recipient route in 10/60 cases and had 0 correct-route certificates. The audit replayed 1200 standardized handoffs and confirmed byte-identical paired parent-blind states after G0.

An additional noisy test assigned each mode the true operands in exactly half the cases, independently across channels. Native and route-grafted students followed the intended channel's arithmetic result in 100.0% and 100.0% of cases. True-answer accuracy was 50.31% for native students, reflecting the selected channel's reliability under conflict.

## Stress beyond the trained modulus

The raw trained G10 weights were also tested analytically at primes 1999 and 4001 with no additional learning. These are post hoc exact certificates, with no inference cap.

| Training modulus | Test modulus | Positive exact margins |
|---:|---:|---:|
| 61 | 1999 | 12/12 |
| 61 | 4001 | 2/12 |
| 127 | 1999 | 12/12 |
| 127 | 4001 | 10/12 |
| 251 | 1999 | 12/12 |
| 251 | 4001 | 12/12 |
| 499 | 1999 | 12/12 |
| 499 | 4001 | 12/12 |
| 997 | 1999 | 12/12 |
| 997 | 4001 | 12/12 |

The two parameter loci were architecturally exposed. The grafts establish causal localization within this model, and the protection scalar learns the amount of concentration required by a specified training objective. New circuits, improving updater competence, and arbitrary larger moduli are outside the evidence. [Frozen protocol](../studies/FOURIER_GENOTYPE.md)
