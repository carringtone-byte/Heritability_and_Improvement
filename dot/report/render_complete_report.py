"""Build a paginated report with searchable text and vector figure appendices."""
from pathlib import Path
import re,html,io
import fitz

BASE=Path('report')
NARRATIVE=(BASE/'REPORT_NARRATIVE.md').read_text(encoding='utf8')
SUPP=(BASE/'FIVE_SEED_SUPPLEMENT.md').read_text(encoding='utf8')
SUPP=re.sub(r'\n(?=\| (?:Adaptive G10 comparison|Repair \| Mode 1 accuracy))','\n\n',SUPP)
UPD=(Path('blend_mech')/'DOSE_ADDENDUM.md').read_text(encoding='utf8')
NARRATIVE=NARRATIVE.replace('persistence after anchor removal has not been tested.', 'anchor removal was not tested in that original panel; the follow-up is now in Section 10.')
NARRATIVE=NARRATIVE.replace('We have not removed the anchor and followed its decay.','Section 10 reports a matched withdrawal experiment over five fresh-weight handoffs.')
NARRATIVE=NARRATIVE.replace('Neither was run for this report.', 'The withdrawal follow-up is now reported in Section 10; architectural and modulus transfer remain untested.')
head='**Dose-audit update.** All 4,200 descendant checkpoints reproduced the original sweep exactly on its recorded metrics. Across 0% to 100% founder blending, the intended Fourier triad share rose 14.4% to 45.7%, while arithmetic after removing that mode fell 93.1% to 72.9%. After dropping a 5% anchor, five additional fresh-weight handoffs still retained +0.104 nats over the never-anchored line (paired 95% interval [0.088, 0.123]), but −0.056 nats below continuing the anchor. Section 10 controls terminal packet shape and shows the full dose and withdrawal curves.'
NARRATIVE=NARRATIVE.replace('## 1. Research question',head+'\n\n## 1. Research question',1)
import csv,json
PARETO=Path('blend_sweep')
rows=list(csv.DictReader((PARETO/'Founder_Blend_Pareto.csv').open(encoding='utf8')))
assert [int(row['founder_weight_pct']) for row in rows]==[0,5,10,30,50,70,100]
def interval(r, names, digits):
    v=[float(r[n]) for n in names]
    return f'{v[0]:+.{digits}f} [{v[1]:+.{digits}f}, {v[2]:+.{digits}f}]'
table=['| Founder weight | Accuracy change vs. 0% (pp) | Causal change vs. 0% (nats) | Mean frontier | Bootstrap on frontier | Bootstrap gate pass |',
       '|---|---|---|---|---|---|']
for r in rows:
    x=interval(r,['delta_accuracy_pp','delta_acc_lo','delta_acc_hi'],2)
    y=interval(r,['delta_causal_nats','delta_causal_lo','delta_causal_hi'],3)
    table.append(f"| {r['founder_weight_pct']}% | {x} | {y} | {'Yes' if r['on_mean_frontier']=='True' else 'No'} | {float(r['bootstrap_frontier_fraction']):.1%} | {float(r['bootstrap_preset_pass_fraction']):.1%} |")
S=json.loads((PARETO/'SUMMARY.json').read_text(encoding='utf8'))['10']
split=['| Omitted split | 5% accuracy change (pp) | 5% causal change (nats) | 10% accuracy change (pp) | 10% causal change (nats) |',
       '|---|---|---|---|---|']
for j,l in enumerate(('A (192307)','B (247733)','C (320593)')):
    vals=[]
    for d in (5,10):
        for m,precision in [('split_accuracy',2),('split_causal',3)]:
            xs,ys=S[str(d)]['pool'][m],S['0']['pool'][m]
            vals.append(f'{sum(xs[k]-ys[k] for k in range(3) if k!=j)/2:+.{precision}f}')
    split.append('| '+' | '.join([l]+vals)+' |')
EXTRA=(BASE/'PARETO_AND_REPRODUCIBILITY.md').read_text(encoding='utf-8-sig').replace('{{PARETO_TABLE}}','\n'.join(table)).replace('{{SENSITIVITY_TABLE}}','\n'.join(split))
summary="**Pareto update.** The two tested weights that clear the preset mean balance rule are 5% and 10%. At 5%, causal reliance climbs by +0.123 nats (+0.097 to +0.153), while arithmetic changes by +0.025 pp (-0.70 to +0.73). Moving to 10% buys another +0.059 nats for 0.78 pp of accuracy. The unanchored policy falls off the frontier of the measured means but reappears in 46.8% of paired seed resamples; the apparent dominance is not robust. See Section 11."
nav = '''### How to read this report
- Sections 1–2: research question, data partitions, model and measurement.
- Sections 3–4: original inheritance and bounded recipe-search results.
- Sections 5–8: causal interventions, failed baselines, limits and prior work.
- Sections 9–10: five-seed replication blocks, seven-ratio audit and withdrawal.
- Sections 11–12: accuracy–preservation frontier, uncertainty, derivation and reproducibility.
- Figure atlas: the Pareto chart first, then the dose curves, mechanism panels and error-bar figures.'''
NARRATIVE=NARRATIVE.replace('## 1. Research question',summary+'\n\n'+nav+'\n\n## 1. Research question',1)
NARRATIVE=NARRATIVE.replace('Use CONTENTS and accompanying scripts','Use README.md, HANDOFF.md and the accompanying scripts')
MD=NARRATIVE+'\n\n'+SUPP+'\n\n'+UPD+'\n\n'+EXTRA
(BASE/'Fourier_Inheritance_Complete_Research_Report.md').write_text(MD,encoding='utf8')
CSS="""
body { font-family: sans-serif; font-size: 10.2pt; line-height: 1.33; color:#162D37; }
h1 { font-size: 30pt; color:#0F3044; line-height:1.14; margin:12pt 0 11pt; }
h2 { font-size: 22pt; color:#0F3044; line-height:1.15; margin:8pt 0 12pt; }
h3 { font-size: 13pt; color:#006A70; margin:13pt 0 5pt; }
p { margin: 0 0 8pt; }
ul { margin: 2pt 0 9pt; padding-left: 17pt; }
li { margin:3pt 0; }
strong { color:#102F3E; }
em { color:#355767; }
a { color:#007C81; }
table { width:100%; border-collapse:collapse; font-size:8pt; margin:7pt 0 11pt; }
th { color:#154452; font-weight:bold; text-align:left; padding:5pt; border:0.5pt solid #B4CED0; }
td { padding:3.2pt; border:0.5pt solid #C9DDE0; }

code { font-family:monospace; font-size:9pt; color:#365E68; }
"""
def fmt(s):
    s=html.escape(s)
    s=re.sub(r'https?://[^\s<>]+',lambda m:f'<a href="{m[0]}">'+('ICLR proceedings' if len(m[0])>68 else m[0])+'</a>',s)
    for pat,tag in [(r'\*\*(.+?)\*\*','strong'),(r'\*(.+?)\*','em'),(r'\x60([^\x60]+)\x60','code')]:
        s=re.sub(pat,rf'<{tag}>\1</{tag}>',s)
    return s
def parse(source):
    lines=source.splitlines();out=[];i=0
    while i<len(lines):
        s=lines[i].strip()
        if not s:i+=1;continue
        if s.startswith('|'):
            t=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                rr=[x.strip() for x in lines[i].strip()[1:-1].split('|')]
                if not all(re.fullmatch(r'[:\- ]+',x) for x in rr):t.append(rr)
                i+=1
            assert all(len(r)==len(t[0]) for r in t),(t[0],t[-1])
            out.append('<table>'+''.join('<tr>'+''.join(f'<{tag}>{fmt(v)}</{tag}>' for v in r)+'</tr>' for j,r in enumerate(t) for tag in ['th' if j==0 else 'td'])+'</table>')
            continue
        if s.startswith('- '):
            out.append('<ul>')
            while i<len(lines) and lines[i].strip().startswith('- '):out.append('<li>'+fmt(lines[i].strip()[2:])+'</li>');i+=1
            out.append('</ul>');continue
        h=re.match(r'^(#{1,3}) (.+)',s)
        if h:
            t='h'+str(len(h[1]));out.append(f'<{t}>{fmt(h[2])}</{t}>')
        else:out.append(f'<p>{fmt(s)}</p>')
        i+=1
    return ''.join(out)

buf=io.BytesIO();w=fitz.DocumentWriter(buf); page=fitz.paper_rect('a4'); rect=fitz.Rect(55,65,page.width-55,page.height-44)
toc=[]; page_no=0
chunks=re.split(r'(?m)(?=^## )',MD)
chunks=[chunks[0]+'\\n'.replace('\\n','\n')+chunks[1]]+chunks[2:]
for i,block in enumerate(chunks):
    first=block.splitlines()[0].lstrip('# ').strip();toc.append((2 if block.startswith('### A.') else 1,first,page_no+1))
    st=fitz.Story(html=parse(block),user_css=CSS)
    for _ in range(23):
        device=w.begin_page(page);page_no+=1
        more,filled=st.place(rect);st.draw(device);w.end_page()
        if not more:break
    else:raise RuntimeError(f'could not paginate {first}')
w.close()
doc=fitz.open(stream=buf.getvalue(),filetype='pdf')
for i,p in enumerate(doc):
    p.draw_line((55,45),(p.rect.width-55,45),color=(.08,.48,.49),width=1)
    p.insert_text((55,37),'RSI_DOT  /  TECHNICAL REPORT',fontname='hebo',fontsize=8,color=(.09,.39,.43))
    p.insert_text((55,p.rect.height-24),'AI Alignment Hackathon  /  December 2026  /  Working study',fontsize=8,color=(.3,.38,.42))
    p.insert_text((p.rect.width-74,p.rect.height-24),str(i+1),fontname='hebo',fontsize=8,color=(.09,.39,.43))
for name,path,labels in [
    ('Pareto frontier',Path('blend_sweep/Founder_Blend_Pareto.pdf'),['Measured outcomes and paired contrasts']),
    ('Seven-ratio dose response',Path('blend_sweep/Founder_Blend_Sweep.pdf'),['Arithmetic and causal dose response']),
    ('Dose mechanism atlas',Path('blend_mech/Founder_Blend_Mechanism_Atlas.pdf'),['Packet to circuit','Equal-norm and functional ablations','Correct confidence vs wrong-answer shape','Paired anchor withdrawal']),
    ('Expanded seed error bars',BASE/'Expanded_Seed_Error_Bars.pdf',['Transmission and recipe search','Repair by founder mode']),
    ('Five-question mechanism atlas',Path('mech/Five_Figures_Fourier_Inheritance.pdf'),['Where signal fades','Where commitment is encoded','Equal-dose ablation','Direction-specific steering','Preservation versus accuracy'])]:
    p=fitz.open(path);base=len(doc);doc.insert_pdf(p); p.close()
    toc.append((1,name,base+1))
    toc.extend((2,l,base+i+1) for i,l in enumerate(labels))
doc.set_toc(toc);doc.set_metadata({'title':'Fourier inheritance under recursive training','author':'Carringtone Kinyanjui | RSI_dot research','subject':'A controlled modular arithmetic experiment'})
out=BASE/'Fourier_Inheritance_Complete_Research_Report.pdf'
doc.save(out,garbage=4,deflate=True)
doc.close()
chk=fitz.open(out)
texts=[p.get_text() for p in chk]
assert all(len(x.strip())>100 for x in texts) and 'Paired causal change' in ' '.join(' '.join(texts).split()) and 'bootstrap gate' in ' '.join(' '.join(texts).split()).lower() and 'anchor withdrawal' in ' '.join(' '.join(texts).split()).lower()
assert len(chk)>=13
for i in sorted({0,1,*[row[2]-1 for row in toc if row[1].startswith(('11.','12.','Pareto frontier'))],len(chk)-1}):
   chk[i].get_pixmap(matrix=fitz.Matrix(1.0,1.0),alpha=False).save(BASE/f'complete-preview-{i+1:02d}.png')
print('validated',len(chk),'pages',sum(map(len,texts)),'characters'); print(chk.get_toc())
