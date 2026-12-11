"""Build tables, figures and a paired-root report from the verified mod-31 E1 roster."""
import csv
import sys
import hashlib
from html import escape
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

from analyze_transformer_e1 import boot

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "transformer_runs/e1_locked"
OUT = ROOT / "transformer_runs/e1_mod31_report_corrected"
CORRECTION = ROOT / "transformer_runs/e1_mod31_hard_correction/result.json"
STEM = "Transformer_Mod31_Inheritance_Report_Corrected"
MODES = (1, 7)
ARMS = ("soft1", "soft7", "shuffle1", "shuffle7", "replay1", "replay7", "hard")
METRICS = ("spectral", "causal")


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sign(k):
    return 1 if k == 1 else -1


def val(r, g, arm, m):
    return r["generations"][g-1][arm]["score"][m]


def contrast(r, g, k, m, a="soft", b="shuffle"):
    return sign(k)*(val(r,g,f"{a}{k}",m)-val(r,g,f"{b}{k}",m))


def summary(v, seed=729121):
    a,b,c=boot(v,seed)
    return f"{a:+.3f} [{b:+.3f}, {c:+.3f}]"


class Report:
    def __init__(self):
        self.md=[]
        self.pdf=[]
        self.styles=getSampleStyleSheet()
        self.styles["BodyText"].spaceBefore=5
        self.styles["BodyText"].fontSize=10

    def para(self, s, style="BodyText", prefix=""):
        self.md.extend((prefix+s,""))
        self.pdf.append(Paragraph(escape(s),self.styles[style]))

    def section(self, s):
        self.para(s,"Heading2","## ")

    def table(self, cols, rows):
        data=[[str(x) for x in row] for row in [cols,*rows]]
        self.md.extend(["| "+" | ".join(data[0])+" |", "| "+" | ".join(["---"]*len(cols))+" |",
                        *["| "+" | ".join(row)+" |" for row in data[1:]],""])
        tbl=Table(data,repeatRows=1,hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17365B")),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F1F5FA"),colors.white]),
            ("FONTSIZE",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),5),
            ("TOPPADDING",(0,0),(-1,-1),5)]))
        self.pdf.append(tbl)

    def figure(self,p,caption):
        self.md.extend((f"![{caption}]({p.name})","","*"+caption+"*",""))
        self.pdf.extend((Image(str(p),width=445,height=445*6.1/9.2),Paragraph(escape(caption),self.styles["Caption"] if "Caption" in self.styles else self.styles["BodyText"])))

    def save(self):
        (OUT/(STEM+".md")).write_text("\n".join(self.md),encoding="utf8")
        doc=SimpleDocTemplate(str(OUT/(STEM+".pdf")),title=STEM.replace("_"," "),leftMargin=48,rightMargin=48,topMargin=50,bottomMargin=51)
        def footer(c,d):
            c.setFont("Helvetica",8)
            c.setFillColor(colors.HexColor("#425467"))
            c.drawString(48,30,"TRANSFORMER / FOURIER INHERITANCE")
            c.drawRightString(565,30,str(d.page))
        doc.build(self.pdf,onFirstPage=footer,onLaterPages=footer)


def main():
    global OUT, STEM
    interim="--interim" in sys.argv[1:]
    if interim:
        OUT=ROOT/"transformer_runs/e1_status_report"
        STEM="RSI_Transformer_Mod31_and_Mod61_Status"
    data, ana, manifest = (read(RUN/f) for f in ("result.json","analysis.json","manifest.json"))
    cfg=ROOT/"transformer_e1_lock.json"
    assert manifest==read(cfg) and ana["source_sha256"]==sha(RUN/"result.json")
    roots=data["roots"]
    assert data["locked_test"] and len(roots)==5 and [(r["root"],r["split"]) for r in roots]==[tuple(x) for x in manifest["roots"]]
    if not interim:
        corrected=read(CORRECTION)["roots"]
        assert [(r["root"],r["split"]) for r in corrected] == [tuple(x) for x in manifest["roots"]]
        for r,c in zip(roots,corrected):
            assert [x["g"] for x in c["generations"]]==list(range(1,11))
            assert c["generations"][0]["sha256"]==r["generations"][0]["hard"]["sha256"]
            for i,x in enumerate(c["generations"]):
                r["generations"][i]["hard"]=x
    aud=[]
    for r in roots:
        assert len(r["generations"])==10
        for g, block in enumerate([r["founders"],*r["generations"]]):
            assert set(block)==set(("1","7") if g==0 else ARMS)
            for name,x in block.items():
                f=RUN/str(r["root"])/(f"g{g:02d}_{name}.pt" if g else f"founder_{name}.pt")
                if interim and g>1 and name=="hard": continue
                if not interim and g and name=="hard": f=ROOT/x["checkpoint"]
                assert sha(f)==x["sha256"]
                s=x["score"]
                aud.append(dict(root=r["root"],split=r["split"],generation=g,arm=name,
                                **{k:s[k] for k in ("accuracy","correct","n","ce","spectral","causal","probability_marker")},
                                **{f"ab{k}":v for k,v in s["ablation"].items()},
                                **{f"head{i}":v for i,v in enumerate(s["head_ce_delta"])},
                                **{f"power{i+1}":v for i,v in enumerate(s["powers"])},
                                path=f.relative_to(ROOT).as_posix(),sha256=x["sha256"]))
    assert len(aud)==(315 if interim else 360) and ana["checkpoints_verified"]==360
    OUT.mkdir(exist_ok=True)
    with (OUT/"mod31_all_checkpoints.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(aud[0]));w.writeheader();w.writerows(aud)
    rep=Report()
    rep.para("Does a Fourier preference survive ten Transformer generations?","Title","# ")
    rep.para("Mod 31 | Locked five-seed study | 8 December 2026","Heading3")
    if interim:
        rep.para("Interim correction: the originally reported hard arm used one-hot labels at G1 only, then forwarded its own predictions. Its G2-G10 rows and trajectory are excluded here. The 45 one-hot reruns are underway. No other comparison or gate changes.")
    else:
        rep.para("Corrected edition: the originally reported hard arm used one-hot labels at G1 only; at G2-G10 it forwarded its own preceding predictions. This edition substitutes 45 matched one-hot retrains, retains the five verified G1 one-hot checkpoints, and does not change any live, shuffled, or founder-replay result or the primary gate.")
    fpass=sum(r["founder_gate"] for r in roots)
    g10=data["endpoints"][-1]
    couples=lambda g,m:[mean(contrast(r,g,k,m) for k in MODES) for r in roots]
    low=g10["soft_min_accuracy"];s10,c10=[couples(10,m) for m in METRICS]
    assert all(abs(a-b)<1e-7 for m in METRICS for a,b in zip(couples(10,m),g10[m+"_paired"]))
    p10=[val(r,10,f"soft{k}","accuracy") for r in roots for k in MODES]
    rep.section("1. Verdict")
    rep.para(f'The preregistered sustained-inheritance criterion {"passed" if ana["sustained_gate"] else "did not pass"}. At generation 10, the live branches averaged {mean(p10):.1%} held-out arithmetic accuracy (minimum {low:.1%}). The paired live-minus-shuffled contrast was {summary(s10,729130)} on normalized spectral power and {summary(c10,729130)} nats on embedding ablation.')
    rep.para("This is a test of computational preference in a modular arithmetic toy, not a test of general alignment or recursive self-improvement. The five seed blocks, not the 360 checkpoints or individual arithmetic pairs, are the independent units for the paired summary.")
    rep.para("Both G10 marker gates cleared in every paired block, but three of ten live models missed the arithmetic floor. This is evidence for an inherited bias, not robust end-to-end preservation. The per-mode tables show why the paired average is not a guarantee that each lineage retains its assigned computation.")
    rep.section("2. Design and controls")
    rep.para("The model is a one-block, four-head ReLU Transformer with width 96, learned embeddings, residual MLP and a readout token. Addition is evaluated modulo 31. Unordered commutation orbits were assigned as whole units: 396 train, 50 validation and 50 held-out pairs per block. Training used 9,000 AdamW updates, LR 0.003 and weight decay 1.0, with the full training set per step. Initial weights were matched across arms within each generation, and freshly sampled each generation.")
    rep.para("Only the founders received a mode projection on the token embedding table AND a centered single-cosine output-logit objective, for mode 1 or mode 7. Children learned correct arithmetic labels plus a temperature-2 soft target on the same five train pairs with different sums; the packet coefficient was 0.05. No weight, mode ID or architecture restriction passed to children. The target rows themselves stayed fixed.")
    rep.para("Live forwards the immediate predecessor's packet. Shuffled forwards its own lineage's packet after permuting wrong-label probabilities independently by row, retaining correct-label mass and entropy. Hard uses one-hot labels on the same five pairs. Replay forwards the original founder packet in every generation. Replay and live are matched exactly at G1 by design; differences can begin at G2.")
    rep.para("The earlier arithmetic-only v2 calibration scored 97.6% across five held-out seeds. The single-root development study rejected the stronger 0.45 packet dose after a causal/competence tradeoff and selected 0.05. Neither development observation counts as part of this five-root test.")
    rep.section("3. Preregistered gates")
    rep.table(["Requirement","Observed","Status"],[
        ["All founders >=90%, within 5 pp, intended signs",f"{fpass}/5 blocks","Pass" if fpass==5 else "Fail"],
        ["Every live G10 model >=90%",f"{sum(x>=.9-1e-7 for x in p10)}/10; min {low:.1%}","Pass" if low>=.9-1e-7 else "Fail"],
        *[[f"G10 {m}: all paired effects positive",f"{sum(v>0 for v in z)}/5","Pass" if min(z)>0 else "Fail"] for m,z in zip(METRICS,[s10,c10])],
        *[[f"G10 mean {m} contrast >=0.10",f"{mean(z):+.3f}","Pass" if mean(z)>=.1 else "Fail"] for m,z in zip(METRICS,[s10,c10])],
    ])
    rep.pdf.append(PageBreak())
    rep.section("4. Outcomes by arm and generation")
    for g in [1,10]:
        rep.para(f"Generation {g}: raw arm means, before signing by target mode.","Heading3","### ")
        rep.table(["Arm","Accuracy","Loss","Spectral","Ablation diff."],
                  [[a,f"{mean(val(r,g,a,'accuracy') for r in roots):.1%}",*[f"{mean(val(r,g,a,m) for r in roots):+.3f}" for m in ("ce",*METRICS)]] for a in ARMS if not (interim and a=="hard" and g>1)])
        rep.table(["Target","Live - shuffle (spectral)","Live - shuffle (nats)","Live - replay (spectral)","Live - replay (nats)"],
                  [[k,*[summary([contrast(r,g,k,m,b=b) for r in roots]) for b in ["shuffle","replay"] for m in METRICS]] for k in MODES])
    rep.pdf.append(PageBreak())
    rep.section("5. Across-generation trajectory")
    rep.para("At G1, the mode-7 causal effect was already positive against shuffle, whereas the mode-1 causal contrast was negative on average. At G10, both mode means favored live over shuffle on the two markers. None of the four mode-specific G10 live-versus-replay intervals exclude zero. Thus a recent parent's packet can transmit selective reliance, but the experiment does not show that it outperforms retransmitting the founder's original packet.")
    fig,axes=plt.subplots(2,2,figsize=(9.2,6.1),layout="constrained")
    x=range(1,11)
    for ax,m in zip(axes.flat,METRICS):
        for b,col in [("shuffle","#126B86"),("replay","#C35A20")]:
            stats=[boot([mean(contrast(r,g,k,m,b=b) for k in MODES) for r in roots],729120+g) for g in x]
            z,lo,hi=zip(*stats);ax.plot(x,z,"o-",label=f"Live minus {b}",color=col)
            ax.fill_between(x,lo,hi,color=col,alpha=.16)
        ax.axhline(0,color="#37465A",lw=.8);ax.set_title(m+" contrast");ax.legend(fontsize=8);ax.set_xticks(x)
    for a in ARMS:
        if interim and a=="hard": continue
        axes[1,0].plot(x,[mean(val(r,g,a,"accuracy") for r in roots) for g in x],label=a)
    axes[1,0].axhline(.9,color="#37465A",lw=.8,ls=":");axes[1,0].set_title("Held-out arithmetic accuracy")
    axes[1,0].legend(ncols=2,fontsize=7);axes[1,0].set_xticks(x)
    for k in MODES:
        axes[1,1].plot(x,[mean(sign(k)*val(r,g,f"soft{k}","causal") for r in roots) for g in x],"o-",label=f"Live, mode {k}")
    axes[1,1].axhline(0,color="#37465A",lw=.8);axes[1,1].set_title("Signed live embedding effect (nats)")
    axes[1,1].legend(fontsize=8);axes[1,1].set_xticks(x)
    for ax in axes[1]:ax.set_xlabel("Generation")
    fp=OUT/"mod31_trajectory.png";fig.savefig(fp,dpi=180);plt.close(fig)
    rep.figure(fp,"The resampling unit is the seed block. Shading gives 95% paired-root percentile bootstrap intervals, not simultaneous bands.")
    rep.table(["G","Mean live acc.","Min live acc.","Live - shuffled spectral","Live - shuffled nats"],
              [[g,f"{mean(val(r,g,f'soft{k}','accuracy') for r in roots for k in MODES):.1%}",
                f"{data['endpoints'][g-1]['soft_min_accuracy']:.1%}",*[summary(couples(g,m),729120+g) for m in METRICS]] for g in x])
    rep.pdf.append(PageBreak())
    rep.section("6. Per-seed endpoints")
    rep.table(["Root","Founder 1","Founder 7","Gate","G10 live 1","G10 live 7","Spec. diff.","Causal diff."],[
        [r["root"],*[f"{r['founders'][str(k)]['score']['accuracy']:.0%}" for k in MODES],
         "Pass" if r["founder_gate"] else "Fail",*[f"{val(r,10,f'soft{k}','accuracy'):.0%}" for k in MODES],
         f"{s10[i]:+.3f}",f"{c10[i]:+.3f}"] for i,r in enumerate(roots)])
    for k in MODES:
        rep.para(f"Mode {k}: signed endpoint contrast against matched shuffle, and live ablation deltas.","Heading3","### ")
        rep.table(["Root","G1 spec.","G1 causal","G10 spec.","G10 causal","Live ab1","Live ab7","Live ab3"],
                  [[r["root"],*[f"{contrast(r,g,k,m):+.3f}" for g in (1,10) for m in METRICS],
                    *[f"{val(r,10,f'soft{k}','ablation')[str(i)]:+.3f}" for i in (1,7,3)]] for r in roots])
    rep.pdf.append(PageBreak())
    rep.section("7. Mechanistic interpretation and limits")
    rep.para("The spectral measure is the mode-1 minus mode-7 squared amplitude of phase-aligned output logits, normalized by the sum of all 15 non-DC powers. The causal measure is the difference in held-out cross-entropy increases when the 2-D sine/cosine component for mode 1 versus mode 7 is removed from token embeddings. The signed contrasts orient both assigned modes in the same direction before pairing.")
    rep.para("Output power is a signature, not a causal intervention. Embedding removal intervenes on a specific coordinate subspace, but is not a norm-matched perturbation and can change other computations that use that subspace. Nonzero loss effects test dependence in these fitted models, not necessity for arithmetic in general and not the sufficiency of a complete circuit. Single-head deletions are diagnostic only: redundancy and interactions can hide a path. The CSV includes those deletions, the k3 negative-frequency control, the probability marker and the full power spectrum, including results that do not support the hypothesis.")
    rep.para("With only five blocks, bootstrap intervals are descriptive and sensitive to single-root reversals. No selective founder exclusion was allowed. No conclusions about a scale law, generalized alignment or improving the updater follow from this design. Separate architecture/calibration changes prevent a clean attribution of any divergence from the earlier bilinear experiment to the Transformer alone.")
    rep.section("8. Audit and replication")
    if interim:
        rep.para("The included 315 checkpoints were rehashed. A separate provenance audit verified the fitted labels and frozen scores for all 350 original child checkpoints. The CSV omits 45 miswired hard controls; original files remain intact.")
    else:
        rep.para("All 360 checkpoint hashes in the corrected roster were recomputed, including the 45 replacement hard-arm checkpoints. The original miswired control remains available alongside the locked experiment; it is not included in these corrected tables. Individual seed, split, test count, ablations, power values and checkpoint hashes appear in mod31_all_checkpoints.csv. The experiment lock and aggregate JSON sources remain available in the branch.")
    rep.para(f"Run ID (results SHA-256): {sha(RUN/'result.json')}")
    if not interim: rep.para(f"Hard-control correction SHA-256: {sha(CORRECTION)}")
    rep.para(f"Pre-registration SHA-256: {sha(cfg)}")
    if interim:
        rep.pdf.append(PageBreak())
        rep.section("9. Mod 61: scaling pilots, validation only")
        root=ROOT/"transformer_runs"
        p0=read(root/"e1_scale_p61_dev/result.json")
        p1=read(root/"e1_scale_p61_dev_decay/result.json")
        assert not p0["locked_test"] and not p1["locked_test"]
        rep.para("Three arithmetic-only pilots reached 100% validation at 3,000 updates; one later dipped to 38.6% before recovering. The project then ran two separate two-root, G1-only inheritance pilots. The first missed arithmetic gates despite positive paired contrasts. The second doubled the budget to 6,000 updates and decayed the learning rate. Because both changed and roots differ, do not attribute the improvement to decay alone.")
        rows=[]
        for tag,z in [("3k constant",p0),("6k with decay",p1)]:
            for r,sp,ca in zip(z["roots"],z["endpoints"][0]["spectral_paired"],z["endpoints"][0]["causal_paired"]):
                block=r["generations"][0]
                rows.append([tag,r["root"],*(f"{block[a]['score']['accuracy']:.1%}" for a in ("soft1","soft7","hard")),f"{sp:+.3f}",f"{ca:+.2f}"])
        rep.table(["Schedule","Root","Live k1","Live k7","Hard","Paired spec.","Paired CE"],rows)
        rep.para("With 6,000 updates all four projected founders scored 100%, all four live children cleared 90%, and both paired contrasts were positive per seed block. However, in one mode-7 child, the spectral signature aligned with mode 7 while removing mode 1 still hurt more than removing mode 7 (by 3.29 nats). This is not uniform mechanistic preservation.")
        rep.para("Both pilots use the same seven G1 arms, modes 1 and 7, and five matched training pairs. Validation has 189 unordered pairs per root; no test data were scored. Next: freeze the protocol and use at least three fresh seed blocks over ten generations at mod 61. Moduli 127, 251, 499 and 997 have no Transformer inheritance result yet. These experiments do not demonstrate that an updater improves recursively.")
    rep.save()
    print(OUT,flush=True)


if __name__=="__main__":
    main()
