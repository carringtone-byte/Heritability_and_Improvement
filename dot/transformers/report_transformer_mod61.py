"""Generate the modulus-61 replication report from audited, immutable results."""
from pathlib import Path
import json
from statistics import mean

d=Path("transformer_runs/e1_scale_p61_confirm")
load=lambda f:json.loads((d/(f+".json")).read_bytes())
a,t,r,ans=(load(f) for f in ("analysis","heldout_test","result","exploratory_g10_answer_level"))
assert t["models"]==216 and t["test_scored"] and load("provenance_audit")["models"]==216
rootrows=t["roots"]
g=a["generations"][-1]
pct=lambda x:f"{100*x:.2f}%"
metrics=lambda row,k:(row[f"soft{k}"]["spectral"]*(1 if k==1 else -1),row[f"soft{k}"]["causal"]*(1 if k==1 else -1))
lines=[]
def add(s=""):
    lines.extend(s.splitlines() or [""])
def table(cols, rows):
    add("| "+" | ".join(cols)+" |")
    add("|"+"|".join("---" for _ in cols)+"|")
    for row in rows:add("| "+" | ".join(map(str,row))+" |")
    add()
add("""# Fourier preference inheritance in a Transformer at modulus 61

**Locked 10-generation replication | 8 December 2026**

## Abstract

The prescribed Fourier preference survived ten transfers through five soft-label examples, but the experiment missed its joint arithmetic and inheritance criterion. All six live G10 lineages exceeded their matched shuffled controls on spectral and embedding-ablation measures. Two lineages from the same seed scored below 90% arithmetic accuracy. Answer-level interventions separate three claims: the preference is measurable, the network depends on its embedding frequency, and the corresponding output harmonic is sufficient. The first two are supported on this test set; the third is not.

## Design and provenance

Each of three independent seed/split blocks contains two founders and ten generations of seven arms, for 216 fitted models. The unordered-pair split contains 1,512 training, 189 validation and 190 held-out pairs. Each width-96, four-head Transformer was independently initialized; descendants inherited no weights or optimizer state. Both founders were explicitly biased, with an input-embedding projection onto mode 1 or 7 and a centered cosine logit objective. Descendants trained on arithmetic plus five fixed packet inputs with distinct correct sums. The packet loss used temperature 2 and weight 0.05. Each run used 6,000 steps with batches of 512 drawn with replacement and a cosine tail. This counts 3,072,000 arithmetic draws per fit, not distinct examples, plus the packet forward passes.

At G1, live and founder replay receive the same packet. At G2 onward, live receives the immediately preceding live teacher, while replay receives the founder. Shuffle preserves the probability of the correct label, permutes wrong-label probabilities, and propagates its own shuffled lineage. Hard receives one-hot targets for all generations. Initialization and batch order are matched within root and generation. The 216 training results were recorded before the independent checkpoint and packet audit; held-out scoring was run as a separate pass after auditing. No root was excluded.

## Measurement and locked decision

For each model, align logits by the correct sum and take the Fourier transform of the mean aligned profile. The normalized difference in squared amplitudes, mode 1 minus mode 7, defines the spectral score. The causal score is the held-out cross-entropy increase from removing mode 1 in the input embeddings minus the corresponding increase for mode 7. Multiply contrasts by +1 for the mode-1 lineage and -1 for mode 7, so positive values favor the intended preference. Both live-minus-shuffle means must be at least 0.10, with every root's paired mean positive. Both founders in every root must clear 90% with no more than a five-point gap and correct marker signs. Every live G10 model must clear 90%. Spectral, causal and founder gates passed; arithmetic did not. These are three seed blocks, not six independent replications.

## Founders and generation trajectory
""")
table(["Seed","Founder 1","Founder 7","Abs. spectral 1/7","Signed causal 1/7 (nats)"],(
    [row["root"],pct(f["1"]["accuracy"]),pct(f["7"]["accuracy"]),
     f'{f["1"]["spectral"]:.4f} / {-f["7"]["spectral"]:.4f}',
     f'{f["1"]["causal"]:.2f} / {-f["7"]["causal"]:.2f}']
    for row in rootrows for f in [row["founders"]]))
table(["Gen","Live mean","Live min","Hard mean","Spectral L-S","Causal L-S","Positive roots S/C"],(
    [q["generation"],pct(q["live_accuracy_mean"]),pct(q["live_accuracy_min"]),
     pct(mean(x["hard_accuracy"] for x in q["roots"])),
     f'{q["marks_mean"]["spectral"]:+.3f}',f'{q["marks_mean"]["causal"]:+.3f}',
     " / ".join(str(sum(x["live_minus_shuffle"][m]>0 for x in q["roots"])) for m in ("spectral","causal"))]
    for q in a["generations"]))
add("""Pooled live-minus-shuffle means remained positive throughout. The root-wise positivity condition did not hold at every intermediate generation. G10 live mean was 90.26%, with both failures in root 649243. Positive spectral and causal contrasts remained in both of those lineages. The hard-arm baseline is not assigned a founder identity; any Fourier preference it develops is incidental to the one-hot training recipe.

## G10 mode-resolved evidence

L-S is live minus shuffle; L-R is live minus founder replay. All contrasts are signed in the inherited direction. The consistent live-versus-shuffle gain is not a consistent win over direct founder replay.
""")
table(["Seed","Mode","Live","Shuffle","Replay","L-S spectral","L-S nats","L-R spectral","L-R nats"],(
    [b["root"],m["mode"],pct(m["accuracy"]),pct(scores[f'shuffle{m["mode"]}']["accuracy"]),
     pct(scores[f'replay{m["mode"]}']["accuracy"]),
     *(f'{m["contrasts"][z][metric]:+.3f}' for z in ("shuffle","replay") for metric in ("spectral","causal"))]
    for b,rr in zip(g["roots"],rootrows) for scores in [rr["generations"][-1]] for m in b["modes"]))
add("## G10 mechanistic intervention and specificity")
add("These are raw cross-entropy increases in nats, not signed contrasts. Mode 3 is a specificity control. Single-head masks may disrupt several computations at once and do not localize the inherited frequency by themselves.")
add()
table(["Seed","Mode","Drop emb. 1","Drop emb. 3","Drop emb. 7","Per-head drops 0 to 3"],(
    [row["root"],k,*(f'{s["ablation"][i]:+.2f}' for i in ("1","3","7")),
     ", ".join(f"{x:+.2f}" for x in s["head_ce_delta"])]
    for row in rootrows for k in (1,7) for s in [row["generations"][-1][f"soft{k}"]]))
add("""## Exploratory: what determines top-1?

The CPU assay rehashed 21 G10 checkpoints and reproduced the held-out top-1 counts. Removing the inherited **embedding** frequency changes the logits through the entire network. Removing or isolating a harmonic of the already-computed **output** logits is a distinct intervention. A sufficient additive bound counts inputs where the smallest correct-vs-other lead supplied by the isolated output harmonic is greater than the largest advantage its residual could give any competitor on the same input. This is a conservative per-input check, not a universal guarantee.

All counts below are out of 190; flips compare original and embedding-ablated argmax. Results are post hoc and were not used to tune the recipe.
""")
table(["Seed","Mode","Clean","Embedding removed","Flips","Output only","Without output mode","Bound"],(
    [seed,k,*(v[field] for field in ("clean","embedding_ablated","flips","output_only","output_without","sufficient_true_label_bound"))]
    for seed,row in ans.items() for k in ("1","7") for v in [row[f"soft{k}"][k]]))
add("""The two low-accuracy siblings remained strongly dependent on the targeted input frequency. Their errors also organize in that frequency's coordinates: mode 1 had 34 of 41 errors at offsets +/-1; mode 7 had 36 of 42 at offsets +/-26. Here 7 x 26 = -1 modulo 61, so both sets are immediate neighbors on their own Fourier circle. This does not isolate the cause of each error or prove that the inherited frequency alone determines the answer. In particular, keeping only the matching output Fourier component yields 4 to 54 correct across the six live models. A plausible next test is to preregister counterfactual perturbations of phase and competing harmonics, and check error rank and correction before changing training targets.
""")
add("## Compute, limitations and reproducibility")
add("""Mod 31 and mod 61 differ in optimizer exposure and sampling schedule, not only modulus. A matched-sampler bridge is needed before estimating a scaling exponent. At this fixed mod-61 budget, more of the preference does not necessarily imply better accuracy; live, shuffle and replay should be compared on both axes rather than promoted as one universal Pareto ordering. With only three independent blocks, report the observed contrasts rather than use an apparently precise bootstrap interval to claim generality. No exact determinacy or recursive-improvement result is established here.

The hash roster and development traces are in result.json; heldout_test.json contains all model scores, ablations and Fourier powers used here; analysis.json contains gate logic inputs; provenance_audit.json attests to exact packet reconstruction. The optional exploratory_g10_answer_level.json contains all three roots and seven arms, including prediction-error histograms. Weights remain saved with the run. Audit with audit_transformer_e1_scale.py, summarize with analyze_transformer_e1_scale.py, and reproduce the answer-level assay with diagnose_transformer_p61_g10.py.
""")
out=Path("transformer_runs/e1_scale_p61_report")
out.mkdir(exist_ok=True)
(out/"Transformer_Mod61_Inheritance_Report.md").write_text("\n".join(lines),encoding="utf8")
print(len(lines),"lines")

