from pathlib import Path
import json,re,zipfile,hashlib
from xml.sax.saxutils import escape
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,LongTable,TableStyle,Image as RImage
ROOT=Path(__file__).resolve().parent
D=ROOT/'transformer_runs'/'transformer_full_interp'
def pdf(md,path,title='Transformer mechanistic audit',running_head='RSI_dot   /   Transformer mechanism audit   /   validation evidence'):
    fonts=Path('C:/Windows/Fonts')
    for name,filename in [('AuditSans','segoeui.ttf'),('AuditBold','segoeuib.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/filename)))
    pdfmetrics.registerFontFamily('AuditSans',normal='AuditSans',bold='AuditBold')
    styles={}
    for n,size,lead in [('body',10.4,14.6),('title',27,32),('h2',16,21),('h3',12,17),('cell',8,10.6),('cap',9,12)]:
        heading=n in ('title','h2','h3')
        styles[n]=ParagraphStyle(n,fontName='AuditBold' if heading else 'AuditSans',fontSize=size,leading=lead,
            textColor=colors.HexColor('#164E5E' if heading else '#24333A'),spaceAfter=7 if n!='cell' else 0,
            spaceBefore=6 if heading else 0,keepWithNext=heading)
    def para(z,n='body'):
        z=escape(z).replace(chr(96),'')
        z=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',z)
        z=re.sub(r'\[([^]]+)\]\((https?://[^()]+)\)',r'<link href="\2" color="#076D80">\1</link>',z)
        return Paragraph(z,styles[n])
    doc=SimpleDocTemplate(str(path),pagesize=landscape(A4),rightMargin=43,leftMargin=43,topMargin=43,bottomMargin=37,title=title)
    story=[];ls=md.splitlines();i=0
    while i<len(ls):
        l=ls[i].strip()
        if l.startswith('|'):
            rows=[]
            while i<len(ls) and ls[i].startswith('|'):
                p=[x.strip() for x in ls[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',x) for x in p):rows.append(p)
                i+=1
            h=len(rows[0])
            if not all(len(x)==h for x in rows):
                for row in rows:story.append(para(' | '.join(row),'cell'))
                continue
            w=doc.width*.26
            widths=[w]+[(doc.width-w)/(h-1)]*(h-1) if h>1 else [doc.width]
            tb=LongTable([[para(x,'cell') for x in r] for r in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
            tb.setStyle(TableStyle([('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#EDF4F4')]),
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#D4E6EA')),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3)]))
            story.extend([tb,Spacer(1,8)]);continue
        if l.startswith('!['):
            m=re.match(r'!\[([^]]+)\]\(([^)]+)\)',l)
            if m:
                img=D/m[2]
                if img.exists():
                    with Image.open(img) as im:w,h=im.size
                    width=min(doc.width,370*w/h)
                    story.extend([RImage(str(img),width=width,height=width*h/w),para(m[1],'cap')])
        elif l.startswith('# '):story.append(para(l[2:],'title'))
        elif l.startswith('## '):story.append(para(l[3:],'h2'))
        elif l.startswith('### '):story.append(para(l[4:],'h3'))
        elif l.startswith(('#### ','##### ')):story.append(para(l.split(' ',1)[1],'h3'))
        elif l:story.append(para(l if not l.startswith('- ') else '• '+l[2:]))
        i+=1
    def deco(c,d):
        ww,hh=d.pagesize
        c.setStrokeColor(colors.HexColor('#D4E6EA'));c.line(43,hh-29,ww-43,hh-29)
        c.setFont('AuditSans',8);c.setFillColor(colors.HexColor('#56676D'))
        c.drawString(43,hh-24,running_head)
        c.drawRightString(ww-43,20,str(d.page))
    doc.build(story,onFirstPage=deco,onLaterPages=deco)
def run():
    decoder=(D/'Decoder_Mechanistic_Audit.md').read_text(encoding='utf-8').replace('# Sentence decoder:','## Sentence decoder:',1)
    np=D/'numeric'/'Numeric_Transformer_Causal_Census.md'
    numeric=np.read_text(encoding='utf-8').replace('# Numeric Transformer','## Numeric Transformer',1)
    figs=sorted(D.glob('0[1-5]_*.png'))
    assert len(figs)==5
    assert 'parent-channel fork' in decoder and 'Numeric Transformer causal census' in numeric
    if (D/'EXECUTIVE_SUMMARY.md').exists():summary=(D/'EXECUTIVE_SUMMARY.md').read_text(encoding='utf-8-sig')
    else:summary="""# Transformer mechanistic audit

## Executive summary

The numeric Transformer and written-sum decoder should not be treated as one result. The numeric packet experiment frequently preserved arithmetic without preserving an ancestral mode that alone could determine the answer. The sentence decoder's engineered transport arm let us test that mode at the input, inside attention and the nonlinear block, and at the output. The assays below use original training and validation data only. No sealed test was reopened.

"""
    md=summary+'\n\n'+decoder+'\n\n## Decoder figures\n\n'+''.join(f'![{p.stem[3:].replace("_"," ")}]({p.name})\n\n' for p in figs)
    flow=D/'Decoder_Lineage_Signal_Flow.md'
    if flow.exists():md+='\n\n'+flow.read_text(encoding='utf-8')
    repair=D/'Decoder_Phase_Repair.md'
    if repair.exists():md+='\n\n'+repair.read_text(encoding='utf-8')
    md+='\n\n'+numeric
    more=[p for p in (D/'numeric').glob('*.md') if p!=np]
    for p in more:md+='\n\n'+p.read_text(encoding='utf-8')
    if not any('![Numeric Transformer causal census]' in s for s in md.splitlines()):
        ch=D/'numeric'/'Numeric_Transformer_Causal_Census.png'
        if ch.exists():md+=f'\n\n![Numeric Transformer causal census](numeric/{ch.name})\n'
    gb=D/'numeric'/'Numeric_Transformer_Gate_Borrowing.png'
    if gb.exists() and '](numeric/'+gb.name+')' not in md:
        md+=f'\n\n![Borrowing the numeric Transformer’s ReLU gates](numeric/{gb.name})\n'
    md=re.sub(r'(!\[[^]]*\]\()(Numeric_[^/()]+\.png)\)',r'\1numeric/\2)',md)
    for pic in sorted((D/'numeric').glob('*.png')):
        rel='numeric/'+pic.name
        if '('+rel+')' not in md:
            md+=f"\n\n![{pic.stem.replace('_',' ')}]({rel})\n"
    mdfile=D/'Transformer_Mechanistic_Audit.md';mdfile.write_text(md,encoding='utf-8')
    pdf(md,D/'Transformer_Mechanistic_Audit.pdf')
    files=sorted(D.glob('0[1-8]_*.png'))+[mdfile,D/'Decoder_Mechanistic_Audit.md']+[p for p in (flow,repair) if p.exists()]
    for q in (D/'numeric',D/'decoder'):
        files += [p for p in q.glob('*') if p.is_file() and 'smoke' not in p.name and p.suffix in {'.jsonl','.json','.csv','.png','.md','.txt'}]
    files += [D/'decoder'/b/'results.json' for b in ('forks','channel_forks','phase_lineage')]
    files += [p for pattern in ('*transformer*interp*.py','*transformer_numeric*.py') for p in ROOT.glob(pattern) if p.is_file()]
    files += [ROOT/n for n in ('transformer_p31_sentence_decoder.py','transformer_e1.py','transformer_calibration.py',
        'TRANSFORMER_P31_SENTENCE_PROTOCOL.md','run_transformer_full_interp_forks.ps1','run_transformer_full_interp_channel.ps1','run_transformer_full_interp_phase_lineage.ps1')]
    files += [Path(__file__).resolve()]
    files=list(dict.fromkeys(files))
    with zipfile.ZipFile(D/'Transformer_Mechanistic_Audit_Evidence.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:
            name=p.relative_to(D).as_posix() if p.is_relative_to(D) else 'source/'+p.name
            z.write(p,name)
        z.writestr('MANIFEST_SHA256.json',json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    print(mdfile)
if __name__=='__main__':run()

