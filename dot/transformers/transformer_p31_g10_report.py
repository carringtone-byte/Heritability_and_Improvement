"""Generate figures, report and evidence bundle from exploratory diagnostics."""
import re
from html import escape
from zipfile import ZipFile,ZIP_DEFLATED
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformer_p31_g10_summary import *
from transformer_p31_packet_g10 import ROOT

names=dict(zip(ARMS,('Early live','Continuous live','Founder replay','Early shuffled')))
colors=dict(zip(ARMS,('#087e79','#2c4c83','#b75a24','#8967a0')))
def pct(v):return f'{100*v:.1f}%'
def diff(x):return f'{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]'
def pcid(x):return f'{100*x[0]:+.1f} pp [{100*x[1]:+.1f}, {100*x[2]:+.1f}]'
def line(ax,g,z,color,label,interval=True):
    a=np.array([v[:3] for v in z]);ax.plot(g,a[:,0],'.-',color=color,label=label)
    if interval:ax.fill_between(g,a[:,1],a[:,2],color=color,alpha=.10)
def save(fig,n):
    for ax in fig.axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    fig.savefig(OUT/(n+'.png'),dpi=175,bbox_inches='tight');plt.close(fig)
def group(r,g,a):return sorted([t for t in r if (t['g'],t['arm'])==(g,a)],key=lambda t:(t['root'],t['k']))
def main():
    rr=read(OUT/'rotation.json')['rows'];multi=read(OUT/'multiband.json')['rows'];neur=read(OUT/'neurons.json')['rows']
    ff=read(OUT/'forks.json');assert ff['complete'] and len(ff['rows'])==120
    g=list(range(1,11))
    fig,ax=plt.subplots(1,3,figsize=(12,3.2),layout='constrained')
    for i,(key,title) in enumerate(zip(('wrong_mass','target_conditional','target_wrong'),('Mass on wrong answers','Target vs alternate, given wrong','Fourier signal actually transmitted'))):
        for a in ARMS:
            line(ax[i],g,[paired(vec(pick(j,a,'end'),f'out_packet.{key}')) for j in g],colors[a],names[a])
        ax[i].set(title=title,xlabel='Generation',xticks=(1,2,4,6,8,10))
    ax[0].legend(fontsize=8);save(fig,'Fig1_packet_decay')
    fig,ax=plt.subplots(1,3,figsize=(12,3.2),layout='constrained')
    for i,(key,title) in enumerate(zip(('out_packet.target_wrong','dev.spectral','dev.causal'),('Outgoing packet signal','Validation spectral margin','Validation ablation margin (nats)'))):
        for a in ARMS[:3]:
            vals=[paired(vec(pick(j,a,s),key)) for j,s in [(1,'prefix'),(1,'end'),(2,'prefix'),(2,'end')]]
            line(ax[i],list(range(4)),vals,colors[a],names[a])
        ax[i].set(title=title,xticks=range(4),xticklabels=('G1 3.6k','G1 9k','G2 3.6k','G2 9k'))
    ax[0].legend(fontsize=8);save(fig,'Fig2_matched_break')
    fig,ax=plt.subplots(1,2,figsize=(9.6,3.4),layout='constrained')
    ticks=np.arange(4)
    for i,(key,title) in enumerate(zip(('dropin','dropout'),('Delete Fourier plane of input embeddings','Delete Fourier pair from output logits'))):
        for j,(mode,lab,c) in enumerate((('target','Inherited','#087e79'),('alternative','Strongest other on train','#c7702b'))):
            v=np.array([paired(vec(group(rr,10,a),f'{mode}.{key}')-vec(group(rr,10,a),'acc'))[:3] for a in ARMS])*100
            ax[i].bar(ticks+(j-.5)*.34,v[:,0],width=.34,yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],color=c,label=lab,capsize=2)
        ax[i].set(title=title,ylabel='Accuracy change (pp)',xticks=ticks,xticklabels=('Early','Continuous','Replay','Shuffle'))
    ax[0].legend(fontsize=8);save(fig,'Fig3_ablations')
    fig,ax=plt.subplots(1,2,figsize=(9.6,3.4),layout='constrained')
    ns=[1,2,3,5,8,15]
    for a in ('founder',*ARMS):
        sub=group(multi,0 if a=='founder' else 10,a)
        for i,kk in enumerate(('top','random')):
            line(ax[i],range(6),[paired(vec(sub,f'curve.{n}.{kk}.0')) for n in ns],colors.get(a,'#292929'),names.get(a,'Founder'),False)
    for i,title in enumerate(('Rotate strongest train-ranked modes','Rotate random mode subsets')):
        ax[i].set(title=title,xticks=range(6),xticklabels=ns,xlabel='Number of rotated input modes',ylabel='Predicted +3 answer rate')
    ax[0].legend(fontsize=8,ncol=2,loc='lower right');save(fig,'Fig4_counterfactual_rotation')
    fa=('off','live','mass_only','shape_only','founder','founder_shuffle')
    fig,ax=plt.subplots(1,2,figsize=(11,3.3),layout='constrained')
    fp=[]
    for i,gg in enumerate((2,10)):
        for a,col in zip(fa,('#666','#087e79','#bf9b28','#8967a0','#2c4c83','#b75a24')):
            sub=group(ff['rows'],gg,a)
            z=[paired(vec(sub,f'steps.{t}.spectral')) for t in (0,30,100,300)]
            line(ax[i],[0,30,100,300],z,col,a.replace('_',' '),False)
        ax[i].set(title=f'G{gg}: matched checkpoint forks',xlabel='Updates after step 3,600',ylabel='Validation spectral margin')
    ax[0].legend(fontsize=8,ncol=2);save(fig,'Fig5_packet_forks')
    lines=[]
    def add(s=''):lines.extend(s.strip().split('\n')+[''])
    name='Transformer_Mod31_G10_Mechanistic_Report'
    add("""# Why the Fourier preference did not survive
Mod-31 Transformer / ten generations / 10 December 2026

## Executive conclusion
The early-exposure failure starts at the **sender**, not simply with a G1 child forgetting internally. In the exact shared G1 fork, stopping packet supervision caused the aligned wrong-answer probability signal sent downstream to collapse from 0.669 at step 3,600 to 0.0063 at step 9,000 (99.1% lower), even as G1's average validation ablation margin rose. G2 already showed little target-mode commitment before its own packet was removed. By G10, accurate early-live models used other Fourier modes.

Continuous exposure largely prevented packet collapse, but it did not force the child to use the inherited mode as its dominant arithmetic mechanism. It remained a contributing mode in many lineages; other modes still carried much of the computation. Confidence, circuit use and teaching fidelity are three separate things.

## 1. What the five-example packet carried
On each training row with true answer y, define m = 1 - q(y) and r as the conditional distribution over wrong answers. Define v(j) = cos(2 pi k(j-y)/31) - cos(2 pi k_alt(j-y)/31), with k_alt the other nominated mode (1 or 7). The transferred signal reported here is mean[m * sum_j r(j)v(j)]. The table separates wrong-answer mass from its shape. The true answer contributes exactly zero to this contrast; a uniform wrong distribution also gives zero. These are packet metrics, not the validation spectral marker used for the original gate.

| Model at handoff | Wrong mass | Conditional Fourier shape | Actual packet signal |
| --- | --- | --- | --- |""")
    lines.pop()
    for label,g0,a,stage in [('Founder',0,'founder','end'),('G1 shared prefix',1,'early_live','prefix'),('G1 early live',1,'early_live','end'),('G1 continuous',1,'continuous_live','end'),('G10 early live',10,'early_live','end'),('G10 continuous',10,'continuous_live','end'),('G10 founder replay outgoing',10,'early_replay','end')]:
        t=pick(g0,a,stage);lines.append(f"| {label} | {mean(t,'out_packet.wrong_mass'):.4f} | {mean(t,'out_packet.target_conditional'):.4f} | {mean(t,'out_packet.target_wrong'):+.4f} |")
    add("""Both mass and shape collapse. The G1 packet predictions approach one-hot and the remaining wrong answers are less founder-like. This is more than a calibration effect. For packet loss lambda*T^2 times soft cross-entropy, the logit gradient is lambda*T*(p_student - q_teacher). At fixed true-answer mass, a change of wrong-answer shape changes this gradient only by lambda*T*m times the change in conditional wrong-answer probabilities. As m goes near zero, the objective becomes insensitive to those relative preferences, even if a decoder can still find some pattern in the logits. This is a property of the objective, not a claim about information-theoretic capacity of five floating-point rows.

![Packet decay](Fig1_packet_decay.png)

## 2. Where the lineage breaks
G1 early-live and continuous-live are exact branches from the same step-3,600 model and optimizer state and see the same founder packet before that point. At G1 endpoint, continuous minus early aligned packet signal was """+diff(paired(vec(pick(1,'continuous_live','end'),'out_packet.target_wrong')-vec(pick(1,'early_live','end'),'out_packet.target_wrong')))+""". Yet the early child's signed ablation margin increased from 1.31 to 3.37 nats while its packet collapsed. It could still use some of what it stopped teaching.

At G2, replay and early live used identical fresh initialization and the same schedule and data. Only their incoming packet differed. At step 3,600, swapping back to the unchanged founder packet raised signed validation spectral margin by """+diff(paired(vec(pick(2,'early_replay','prefix'),'dev.spectral')-vec(pick(2,'early_live','prefix'),'dev.spectral')))+""" and ablation margin by """+diff(paired(vec(pick(2,'early_replay','prefix'),'dev.causal')-vec(pick(2,'early_live','prefix'),'dev.causal')))+""" nats. Both contrasts were positive in all five root blocks. This isolates the aggregate incoming-packet effect under early exposure, not which packet attribute is sufficient. The replay children still produced weak outgoing packets after their own packet was withdrawn, but replay bypasses that bottleneck.

![Matched G1 and G2 branches](Fig2_matched_break.png)

## 3. What replaced the inherited mode
I decomposed output logits into all 15 non-DC harmonic pairs, then ran a separate embedding lesion for each input frequency. The strongest non-target frequency is chosen from train-only coherent output power, not retrospectively from validation ablation impact. Founder validation accuracy with only its target output plane was 99.6%. At G10 the early-live target plane alone was at 2.9%, and no model chose the inherited mode as its largest coherent validation output component. Its mean target share of coherent output power was only about 0.004%.

In early-live G10 validation, intact accuracy was 98.0%; deleting the target **input embedding** plane left 97.7%, while deleting the strongest alternative left 17.4%. The root-paired changes were """+pcid(paired(vec(group(rr,10,'early_live'),'target.dropin')-vec(group(rr,10,'early_live'),'acc')))+""" and """+pcid(paired(vec(group(rr,10,'early_live'),'alternative.dropin')-vec(group(rr,10,'early_live'),'acc')))+""". Output-plane deletion agreed (97.7% vs 21.7%). Across the two nominated founder modes, four of the five G10 seed blocks converged to the same strongest validation output frequency despite different intended modes. This is consistent with a shared initialization/data bias under weak packet pressure; it does not separately identify initialization versus split. Oracle correction of target logit phase alone did not improve early-live G10 accuracy.

![Input and output frequency ablations](Fig3_ablations.png)

A stronger causal test rotates selected Fourier components of just one operand's embedding as though that operand increased by 3 mod 31. Rotating all 15 modes exactly reconstructs the explicit operand substitution (positive control). The founder was redirected by its single strongest mode in 99.1% of cases. For G10 early live, one train-ranked mode gave 2.9% predicted shifted answers, the top two gave 86.7%, and the top three 91.7%; random subsets of two modes gave 2.1%. Thus the dominant alternative is important but not sufficient: the operation is distributed across a small set of other modes. Rotation success measures a counterfactual, not a normal accuracy gain.

![Counterfactual operand rotation](Fig4_counterfactual_rotation.png)

## 4. Why continuous exposure and founder replay were only partly reliable
Continuous G10 emitted strong wrong-answer structure (0.418 aligned packet contrast), but the preferred mode was the strongest validation output harmonic in only 1/10 lineages. On validation, deleting the preferred input plane took mean accuracy from 87.8% to 52.3%; deleting the strongest alternative took it to 22.0%. For founder replay the corresponding values were 90.3%, 51.7%, and 27.2%. The preference was real but often shared arithmetic with stronger frequencies. A positive signed marker distinguishes k=1 from k=7, not either mode from all 14 alternatives. An inherited frequency can matter without dominating.

At G10, continuous models had 7/10 held-out Fourier passes, 6/10 arithmetic passes and 5/10 joint passes. Of the five failures, two retained the marker but missed arithmetic, one passed arithmetic but missed the marker, and two missed both. Replay had 6/10 marker passes and 9/10 arithmetic passes, with 5/10 jointly. Stronger packet fidelity did not guarantee either high competence or a stable mechanism.

Two G10 cases show why the failures cannot be explained by packet amplitude alone. Root 991027, mode 1, received a continuous packet with substantial aligned signal (0.365), reached 95.7% held-out arithmetic, yet had near-zero target spectral margin. Root 991039, mode 1, received a stronger continuous packet (0.473), reached a spectral margin of +0.619 and ablation margin of +5.86 nats, yet scored only 62.9% held-out. On validation, oracle phase alignment of that one logit plane moved accuracy from 63.8% to 72.5%: phase error contributed, but correct target phase alone did not restore competence. In root 991039 mode 7, the nominated mode lost to mode 1 on both checks despite a substantial incoming packet. These are case studies, not post-hoc exclusion criteria.

The MLP route supplies almost all coherent target logit contribution where the target survives. At G10, continuous MLP and residual-skip contributions averaged +18.09 and +0.39 in aligned orthonormal-projection units; replay gave +30.24 and +0.51. Removing the MLP left only 4.5% and 7.4% validation accuracy respectively. MLP-only readout retains near-baseline accuracy but still takes attention outputs as input: it is not evidence that attention is dispensable. Single-head lesions reduced accuracy to roughly 40–46% on average in the continuous arm, depending on head. No universal single-head circuit follows from these data.

A train-ranked, same-size neuron lesion localized a frequency-selective MLP contribution: in continuous G10, deleting the 24 units with largest absolute coherent target contribution reduced target readout from 4.69 to 1.19 in basis-normalized units, versus 3.81 for the strongest-other lesion and 4.47 for random same-size lesions. Strongest-other lesions reduced their own readout from 8.87 to 3.70. The ranking and units differ from the above component decomposition by normalization; neuron deletion is not proof of unique or monosemantic units and can also damage the other frequency.

## 5. Can the signal be put back once a child has already started training?
From each of the original G2 and G10 early-live step-3,600 checkpoints, I branched 300 updates from identical weights and optimizer state. Six alternatives: normal arithmetic only, original live packet, founder wrong-answer shape with live mass, live wrong-answer shape with founder mass, unchanged founder packet, and founder packet with shuffled wrong-answer identities. Every branch used the original weight and temperature when the packet was on. These are short, late, exploratory rescues, not reruns from initialization or claims about a full new lineage.

| Gen | Fork packet | Validation accuracy | Spectral margin | Ablation margin (nats) |
| --- | --- | --- | --- | --- |""")
    lines.pop()
    for gg in (2,10):
        for a in fa:
            t=group(ff['rows'],gg,a)
            lines.append(f"| {gg} | {a.replace('_',' ')} | {pct(mean(t,'steps.300.acc'))} | {mean(t,'steps.300.spectral'):+.4f} | {mean(t,'steps.300.causal'):+.3f} |")
    for gg in (2,10):
        t=group(ff['rows'],gg,'founder');u=group(ff['rows'],gg,'founder_shuffle')
        fp.append([gg,diff(paired(vec(t,'steps.300.spectral')-vec(u,'steps.300.spectral'))),diff(paired(vec(t,'steps.300.causal')-vec(u,'steps.300.causal'))),
                   sum(get(r,'steps.300.markers') for r in t),sum(get(r,'steps.300.joint') for r in t)])
    add(f"""Matched founder minus shuffled founder after 300 steps: G2 spectral {fp[0][1]}, ablation {fp[0][2]} nats; G10 spectral {fp[1][1]}, ablation {fp[1][2]} nats. Unchanged founder cleared both markers in {fp[0][3]}/10 (G2) and {fp[1][3]}/10 (G10); joint passes were {fp[0][4]}/10 and {fp[1][4]}/10. Short late exposure on a representation already built under a weak packet is not equivalent to starting with the intact packet. These data do not decide the best early mass/shape factorization.

![Training forks](Fig5_packet_forks.png)

## 6. What I would change
First, make the handoff preserve wrong-answer structure separately from confidence. Use the same five examples but distill the centered wrong-class logit profile or the conditional wrong-answer distribution at a fixed weight, rather than scaling its influence by 1 - q(y). Keep normal hard-label arithmetic as a separate objective. This directly addresses the observed failure, but does not help if the parent's ranking itself has lost the target mode. Test a fully live variant separately from any founder-anchored reference or synthetic frequency projection.

Second, preregister a factorial test on fresh mod-31 roots: live versus founder wrong-answer shape crossed with live versus fixed wrong mass, starting at update 1; add equal total exposure early versus spread across training, and matched shuffle. At G1 and G2 compare both the receiver's internal reliance and its outbound packet before investing in ten more generations. At G10 require arithmetic, causal necessity, and evidence that the intended mode beats the strongest alternative under matched intervention; retain the positive control using explicit operand substitution. For stronger mechanistic preservation also test whether intervention-restricted logits alone are sufficient. Report a Pareto frontier rather than optimizing spectral margin in isolation.

## Audit and limits
790 audited path records (including trajectory prefixes and G1 byte aliases), 410 endpoints including ten founders, one-operand interventions across all endpoints, 130 endpoint records for neuron lesions, 50 for multi-frequency counterfactual tests, and 120 short optimizer branches. Fixed-weight probes used stored training rows or 69 validation pairs per root; rankings that could determine an intervention target were learned from training only. No new held-out queries; original held-out results quoted as already frozen. Existing checkpoints were never changed. Phase repair uses correct validation labels as an oracle and is a diagnostic only. Five independent roots; both modes within each root are averaged before descriptive 95% bootstrap resampling. Small sample, exploratory comparisons, no multiplicity adjustment, one modulus, no claim about RSI or larger models. We did not causally isolate optimizer hyperparameters, per-example packet coverage, or a complete minimal neuron-level circuit.

Prior context: [Nanda et al., Progress Measures for Grokking via Mechanistic Interpretability](https://openreview.net/pdf/4a139897d29f8bd1c37ac9483d9e6ac2fa5ec8fb.pdf) establishes the Fourier view of modular-addition Transformers, and [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) motivates using soft predictions. The packet-decay and circuit-switch results here are from this run, not those papers.
""")
    md=OUT/(name+'.md');md.write_text('\n'.join(lines),encoding='utf8')
    render_pdf(md)
    zpath=OUT/'Transformer_Mod31_G10_MechInterp_Evidence.zip'
    with ZipFile(zpath,'w',ZIP_DEFLATED) as z:
        for f in OUT.iterdir():
            if f.suffix in ('.png','.json','.md','.pdf'):z.write(f,f.name)
        for f in sorted(ROOT.parents[1].glob('transformer_p31_g10_*.py')):
            z.write(f,'code/'+f.name)
        for n in ('transformer_p31_packet_g10.py','transformer_p31_packet_timing.py','transformer_p31_dose_duration.py','transformer_e1.py','transformer_e2_candidate.py','transformer_calibration.py'):
            z.write(ROOT.parents[1]/n,'code/'+n)
        for n in ('heldout.json','audit.json','manifest.json'):z.write(ROOT/n,'original/'+n)
    with ZipFile(zpath) as z:assert z.testzip() is None and z.read(md.name)==md.read_bytes()
    print('Verified',zpath,fp)
def render_pdf(md):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from PIL import Image as PIL
    st=getSampleStyleSheet()
    st['BodyText'].fontSize=10;st['BodyText'].leading=15;st['BodyText'].spaceAfter=9
    st['Title'].alignment=TA_LEFT
    st['Heading2'].textColor=colors.HexColor('#143d4f')
    def rich(s):
        s=escape(s)
        s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',s)
        s=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',r'<link href="\2" color="#13746b">\1</link>',s)
        return s
    elems=[];table=[]
    def emit_table():
        if not table:return
        n=len(table[0]); col=([145]+[315/(n-1)]*(n-1))
        t=Table([[Paragraph(rich(x),st['BodyText']) for x in a] for a in table],colWidths=col,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dbe9ec')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#b8cacc'))]))
        elems.extend([t,Spacer(1,10)]);table.clear()
    for s in md.read_text(encoding='utf8').splitlines():
        if s.startswith('|'):
            if not s.startswith('| ---'):table.append([a.strip() for a in s.strip('|').split('|')])
            continue
        emit_table()
        if s.startswith('# '): elems.append(Paragraph(rich(s[2:]),st['Title']))
        elif s.startswith('## '): elems.append(Paragraph(rich(s[3:]),st['Heading2']))
        elif s.startswith('!['):
            alt,p=re.match(r'!\[(.*?)\]\((.*?)\)',s).groups()
            with PIL.open(OUT/p) as pp:w,h=pp.size
            elems.append(KeepTogether([Image(str(OUT/p),width=480,height=h/w*480),Paragraph(rich(alt),st['Italic']),Spacer(1,10)]))
        elif s:elems.append(Paragraph(rich(s),st['BodyText']))
    emit_table()
    def foot(c,doc):
        c.setFont('Helvetica',9);c.setFillColor(colors.HexColor('#54616b'));c.drawString(55,32,'MOD-31  /  MECHANISTIC INTERPRETABILITY');c.drawRightString(540,32,str(doc.page))
    SimpleDocTemplate(str(md.with_suffix('.pdf')),pagesize=(595.27,841.89),leftMargin=55,rightMargin=55,topMargin=48,bottomMargin=48,title='Why the Fourier preference did not survive').build(elems,onFirstPage=foot,onLaterPages=foot)
if __name__=='__main__':main()


