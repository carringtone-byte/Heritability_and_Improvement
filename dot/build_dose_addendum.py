"""Render a standalone numerical appendix for the founder-dose mechanism study."""
from pathlib import Path
from statistics import mean
import json
p=Path('blend_mech')
x=json.loads((p/'AUDIT_SUMMARY.json').read_text())
D=x['model']['pool']; W=x['withdrawal']; C=x['splice']['pool']
raws=list((p/'checkpoints').glob('*/replay_check.json'))
max_diff=max(max(json.loads(r.read_text())['stage_max_abs'].values()) for r in raws)
count=sum(json.loads(r.read_text())['rows'] for r in raws)
base=json.loads(Path('blend_sweep/SUMMARY.json').read_text())['10']
def f(x,n=3,m=1):
    return f'{x[0]*m:.{n}f} [{x[1]*m:.{n}f}, {x[2]*m:.{n}f}]'
def e(a,k):return D[str(a)]['estimate'][k]
title='## 10. Founder-dose mechanism audit: all seven mixture ratios'
intro=f"""**Scope and replay.** This extension audits the new seven-dose bilinear sweep (0%, 5%, 10%, 30%, 50%, 70%, 100% founder probability). It does not claim results for separate Codex experiments. The original dose results saved metrics, not trained weights; I replayed the identical runs and saved every stage. The {count:,} reconstructed checkpoints across six cohort files reproduce all logged readouts with maximal absolute replay error {max_diff:.1g}. The CPU scorer rechecks clean accuracy and cross-entropy within rounding/tie tolerances and verifies the analytically computed Fourier coefficient against direct enumeration. Each original packet uses the same five inputs, same clean corpus, same recipe, same update count and fresh paired weights. There are five independent seed blocks on each of three fixed splits (15 total), two modes, and two fresh starts per seed-mode. All intervals resample the 15 paired seed blocks stratified within split, not the 60 descendants or individual sums.

**Main finding.** Stronger founder mixtures reinforce one known mode and progressively reduce the performance of the complementary circuit. This is why nearly perfect mode-check pass rates aren't a full performance story. The direction of the dose-response appears at four levels: probabilities, embeddings, exact bilinear Fourier triads and causal ablation. By holding the source teacher fixed in a terminal splice, we also found that the immediate contribution is much smaller than the full difference between independently evolved lineages. We tested anchor withdrawal separately rather than mistaking a continuously supplied signal for autonomous retention.

### 10.1 Terminal accuracy and mechanism over seven ratios
Causal contrast is matching-mode minus rival-mode test loss increase. It is not an accuracy difference. Gate passes require both the signed phase and causal criteria, reported as counts rather than bootstrap sample size.
"""
rows=['| Founder weight | Arithmetic % | Causal nats | Gate passes |', '|---|---|---|---|']
for a,b in base.items():
 o=b['pool']; rows.append(f"| {a}% | {f(o['accuracy'],2,100)} | {f(o['causal'])} | {o['passes']}/60 |")
mid="""### 10.2 Mechanism: where the probability pattern goes
The table traces intended-minus-rival output probability moments in the actual incoming five packets, intended Fourier energy in the learned numerical token embeddings, and the fraction of energy within exact diagonal arithmetic triads carried by the intended one. The triad share is **not** the fraction of energy in the entire model or in all off-diagonal three-axis Fourier terms. The effective triad count is exp(entropy) over the 15 diagonal-pair powers. Declining effective count indicates concentration within that family.

For the bilinear model z(a,b,c) = 2 sum_j E(a,j)E(b,j)U(j,c), the full-grid coefficient at (k,k,−k) is exactly 2 sum_j Ehat(k,j)^2 Uhat(j,−k), using normalized DFTs on the residue axes. Twice its real part gives the corresponding cosine amplitude. This equality is checked against full-grid enumeration on representative checkpoints. All clean accuracy, loss, ablations and splice results below use held-out pairs, not full-grid scores.
"""
rows2=['| Dose | Packet gap | Embedding target share % | Target triad share % | Effective triads |','|---|---|---|---|---|']
for a in D:rows2.append(f"| {a}% | {f(e(a,'packet_gap'))} | {f(e(a,'embed_share'),1,100)} | {f(e(a,'triad_share'),1,100)} | {f(e(a,'effective_triads'),2)} |")
part="""### 10.3 Functional decomposition and causal controls
With the intended input subspace retained and everything else removed, arithmetic remains poor at every dose. With the intended subspace removed, the complementary circuit does much better, but it weakens as founder weight rises. This supports a change in how work is distributed, not transmission of an entire standalone founder algorithm. The terminal interventions do not alone prove that reduced complement performance is the only mediator of training-time accuracy loss.

Projecting the embedding table onto the intended mode, rival mode or mode 3 gives three perturbations. For each model choose the smallest of those norms and scale all deletions to that common Frobenius magnitude before comparing CE. This rules out amount removed as an explanation within a single model; it does not equate absolute intervention sizes across models. The complete audit JSON also includes matched/rival full deletions, margin changes, rescued vs lost predictions, and within-mode, rest-only and cross-term logit accounting.
"""
rows3=['| Dose | Only intended: acc. % | Without intended: acc. % | Norm-matched CE: intended / rival / mode 3 |', '|---|---|---|---|']
for a in D:rows3.append(f"| {a}% | {f(e(a,'target_only_acc'),1,100)} | {f(e(a,'rest_acc'),1,100)} | "+' / '.join(f(e(a,k)) for k in ('equal_target','equal_rival','equal_k3'))+" |")
part4="""### 10.4 Same-parent splice: isolate confidence from shape
For each dose and lineage, take that **same** G9 parent's unblended probabilities. Then train G10 children with either (i) only the blend's probability of the correct answer; (ii) only its conditional wrong-answer shape; (iii) both, the original blend; or (iv) neither, the immediate parent unmodified. All four use the same five rows, same true labels and identical random initialization. The both arm is checked against the original numerical result. Table entries are paired changes from the same parent without the blend. The conditional-shape substitution preserves correct-answer probability exactly but not entropy. The interaction is available in the JSON.

Do not confuse the same-parent terminal change with the ancestral dose contrast. The same-parent starting material already encodes earlier anchor exposure. This one-step experiment asks what the current mixture adds, whereas the original sweep asks what a different mixture history does.
"""
rows4=['| Dose | Confidence only: causal Δ | Shape only: causal Δ | Both: causal Δ | Both: arithmetic Δ pp |','|---|---|---|---|---|']
for a in C:
 d=C[a]['differences'];rows4.append(f"| {a}% | {f(d['confidence'][1])} | {f(d['shape'][1])} | {f(d['blended'][1])} | {f(d['blended'][0],2,100)} |")
part5="""### 10.5 Withdrawal: persistence is finite in this test
Beginning with the reconstructed generation-10 teachers, branch previously anchored lineages into continued anchoring or abrupt withdrawal. Every child remains fresh-weight, the trained recipe stays fixed, and the packet stays at five examples. Include the never-anchored line as a separate comparator. This is a new observational window with paired fresh seeds (five further handoffs), not retrospective reinterpretation of old figures. Each cell is a paired signed-causal contrast against never-anchored, or continued anchor where explicitly labeled.
"""
rows5=['| Previous dose | After first withdrawal vs never | After fifth vs never | After fifth vs continued |','|---|---|---|---|']
for a,r in W.items():
 if a!='0':rows5.append(f"| {a}% | {f(r['1']['withdraw_vs_never'][1])} | {f(r['5']['withdraw_vs_never'][1])} | {f(r['5']['withdraw_vs_keep'][1])} |")
note="""### 10.6 Reproducing the extension
Original dose code and aggregates: run_blend_sweep.py, score_blend_sweep.py, blend_sweep/SUMMARY.json. Reconstruction: checkpoint_blend_sweep.py and blend_mech/checkpoints. Derived experiments: audit_blend_models.py, splice_blend_packet.py and withdraw_blend_anchor.py, each run on recipe_mainA, report_seed_A, recipe_mainB, report_seed_B, mech_confirmC and report_seed_C. Final tables and figure data: summarize_blend_mech.py, build_dose_addendum.py, blend_mech/AUDIT_SUMMARY.json and the six cohort JSON families. The extension's figures are appended in the updated PDF; the first-report mechanism atlas is retained unchanged. Methods, controls and citations from the earlier sections still apply.
"""
start=['# Founder-dose audit numerical addendum','Standalone appendix to the revised report.']
md='\n\n'.join([title,intro,'\n'.join(rows),mid,'\n'.join(rows2),part,'\n'.join(rows3),part4,'\n'.join(rows4),part5,'\n'.join(rows5),note])
(p/'DOSE_ADDENDUM.md').write_text(md+'\n',encoding='utf8')
print('Wrote dose addendum',len(md))
