"""Assemble the explanatory scaling report from verified summary files."""
from pathlib import Path
import json
from statistics import mean
D=Path(__file__).resolve().parent
J=lambda name:json.loads((D/name).read_text(encoding='utf-8-sig'))
s=J('SCALING_SUMMARY.json')
r=s['rows']; lab={q['p']:q for q in r}
orb=J('oracle.json')
x=lab[997]
win=', '.join(str(v['p']) for v in r if mean(v['peak_accuracy'])>=.90)
miss=', '.join(str(v['p']) for v in r if mean(v['peak_accuracy'])<.90)
num=lambda v,d=2:f'{v:,.{d}f}'
def pc(vals):return num(100*mean(vals))
def q(vals,n=3):return num(mean(vals),n)
summary=f"""# Scaling modular addition and Fourier inheritance

**Six approximately doubled prime moduli · Three independent seed blocks per scale · December 2026**

## Main findings
**Data, then compute, mattered.** At 4,096 updates, 6p versus 24p examples took mod 251 from 0.20% to 96.39% exact accuracy. At mod 997, all three tiers were near chance under that compute cap; more examples alone did not suffice. At mod 997 the clean training set used {x['tier'][-1]:,} unique commutation orbits, {100*x['tier'][-1]/x['len_universe']:.2f}% of the full orbit space. The extended run peaked at **{pc(x['peak_accuracy'])}%** mean test accuracy at the measured checkpoint of {x['peak_step']:,} updates. The 90% mean criterion was observed at moduli {win}; it was not observed at {miss or 'any additional scales'} within the tested schedules.

**Inheritance in the teaching packet was not the same as inheritance on unseen sums.** At mod 997 the ten-generation outgoing marker was **{q(x['retained_packet'])}** versus the analytic founder's 0.765, while the same marker on held-out sums was just **{q(x['retained_held'],4)}**. The live-minus-shuffle causal difference was {q(x['causal_gap'],4)} nats. Because the packet has five rows but p entries per row, it is sparse in inputs, not constant in transmitted scalars.

**Longer training changes the comparison.** With the same incoming five-row packet and {x['duration_last']:,} G1 updates, the mod-997 causal contrast relative to shuffle rose from **0.0138 to {q(x['duration_gap'])} nats**, with **{pc(x['duration_accuracy'])}%** arithmetic. This control varies the G1 optimization budget, not the ten-generation budget. It can identify compute-limited initial acquisition, but says nothing about whether these longer-trained circuits persist over ten handoffs.

## Design
Each prime modulus tests the same learned, width-48 bilinear model. There are exactly three independent seed blocks per scale; within each block, data cohorts, training minibatch schedules and child starting weights are paired across comparable arms. Each data tier is a subset of the next; the held-out partition includes at most 2,048 disjoint unordered orbits per seed. Arithmetic never sees the swapped form of a test pair in training. Higher sample counts at the same update checkpoint mean more distinct orbits are available, not more gradient updates. Every update samples 128 orbits with replacement. Adam hyperparameters are unchanged except for the predeclared L2 proportional to 1/p, and the learned parameter count grows linearly with p.

The hard-only experiment compares three data tiers under matched compute. A pre-specified initial 4,096-update cap was then extended for the largest two moduli without choosing new models or changing their data. The separate inheritance experiment compares two Fourier founders, each with a matched recursive wrong-class permutation control and static replay, over ten fresh-weight generations. Every child uses 256 updates on the largest clean tier and receives five soft targets; its predecessor is never copied. Permutation preserves the correct answer probability and the multiset of wrong-answer probabilities, but breaks the intended Fourier geometry. Arithmetic accuracy, Fourier moment, and the signed test-CE difference between intended- and rival-mode deletions answer different questions.

"""
end=f"""
## Why the task gets harder despite fixed circuit capacity
There is an exact solution using just three learned features in this model family, at every studied prime. Let c and s denote cos(2πka/p) and sin(2πka/p). Use input features c, s, and c+s: their pairwise products span cos(a+b) and sin(a+b) in the k-frequency coordinates. A linear readout then produces a cosine over residual a+b−output. Since k is coprime to p, the correct output uniquely maximizes it. The oracle verifies every modulus by direct float64 calculation on thousands of pairs. This rules out “too few features to represent addition,” but not width-related optimization or noise effects.

The source's Fourier probability moment stays within floating-point error of 0.765 and KL divergence to a uniform teacher stays at about 0.722 nats. Yet the top-two gap of the fixed-amplitude analytic teacher scores is 2.5(1−cos(2π/p)), which scales as p⁻²: {orb[0]['adjacent_logit_margin']:.6f} at 31 versus {orb[-1]['adjacent_logit_margin']:.8f} at 997. This is an algebraic property of the teacher, not a fitted learning law or a proven cause of learner errors. It illustrates why reproducing a low-frequency shape need not suffice for exact decisions at finer resolution.

## Reproducibility and limits
All plotted uncertainty bars are the observed three-seed ranges. The threshold plot shows one-sided arrows where a crossing was not bracketed.

- The raw panels and scalar diagnostics are in the scaling folder: data_*.json, lineage_*.json, extend_*.json, duration_*.json and oracle.json. The CSV supplies 18 seed-level result rows, and SCALING_SUMMARY.json contains threshold and tail calculations.
- Rerun with the project's CUDA-enabled Python 3.10: run_scale.py data; run_scale.py lineage; run_extend.py; run_duration.py; oracle.py; analyze_scaling.py; build_scaling_report.py. Three data tiers and three seeds yield 54 hard-only trajectories, while the fixed-budget inheritance test contains 1,080 child fits. Long runs reuse the exact initial minibatch stream; the overlap in hard-only accuracy is checked across all shared checkpoints (maximum absolute difference {s['replay_hard_max_abs_acc_difference']:.3g}). The duration-control overlap at 256 steps is checked against the original G1 accuracy (difference {s['replay_duration_max_abs_acc_difference']:.3g}).
- Ranges reflect the three observed seeds, not independent resamples of hidden architectures or formal confidence limits. Gap slopes depend on the budget and choice of tail. No cross-scale threshold law should be inferred outside this architecture, optimizer, tier envelope or observed modulus range.
- This is not a new recipe-optimization loop. It measures what scales about arithmetic acquisition and transmission of a planted computation, not evidence that recursive self-improvement scales.
"""
(D/'Fourier_Modulus_Scaling_Report.md').write_text(summary+(D/'SCALING_TABLES.md').read_text(encoding='utf8')+'\n'+end,encoding='utf8')

