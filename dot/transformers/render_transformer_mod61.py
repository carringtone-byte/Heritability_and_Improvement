"""Render the audited mod-61 report and evidence archive."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from html import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, SimpleDocTemplate, KeepTogether
import fitz
from PIL import Image

d=Path("transformer_runs/e1_scale_p61_report")
md=d/"Transformer_Mod61_Inheritance_Report.md"
pdf=md.with_suffix(".pdf")
lines=md.read_text(encoding="utf8").splitlines()
ink=colors.HexColor("#10253A")
teal=colors.HexColor("#176761")
rule=colors.HexColor("#DBE5EA")
body=ParagraphStyle("body",fontName="Helvetica",fontSize=9.8,leading=12.5,textColor=ink,spaceAfter=8)
title=ParagraphStyle("title",parent=body,fontName="Helvetica-Bold",fontSize=26,leading=29,spaceAfter=13)
heading=ParagraphStyle("heading",parent=body,fontName="Helvetica-Bold",fontSize=14,leading=17,textColor=teal,spaceBefore=8,keepWithNext=True)
cell=ParagraphStyle("cell",parent=body,fontSize=8,leading=10,spaceAfter=0)
head=ParagraphStyle("head",parent=cell,fontName="Helvetica-Bold",textColor=colors.white)
story=[]
i=0
W=A4[0]-88
while i<len(lines):
    s=lines[i];i+=1
    if s.startswith("|"):
        raw=[]
        while True:
            cells=[c.strip() for c in s.strip("|").split("|")]
            if not all(c and set(c)=={"-"} for c in cells):
                raw.append(cells)
            if i>=len(lines) or not lines[i].startswith("|"):
                break
            s=lines[i];i+=1
        n=len(raw[0])
        widths=([W/n]*n if n!=6 else [W*.13,W*.09,W*.14,W*.14,W*.14,W*.36])
        rows=[[Paragraph(escape(q),head if j==0 else cell) for q in row] for j,row in enumerate(raw)]
        tab=Table(rows,colWidths=widths,repeatRows=1,hAlign="LEFT")
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),teal),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F0F5F5")]),("LINEBELOW",(0,-1),(-1,-1),.6,rule),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
        story.append(KeepTogether([tab,Spacer(1,8)]))
    elif s.startswith("# "):
        story.append(Paragraph(escape(s[2:]),title))
    elif s.startswith("## "):
        story.append(Paragraph(escape(s[3:]),heading))
    elif s:
        parts=escape(s).split("**")
        s="".join(p if j%2==0 else "<b>"+p+"</b>" for j,p in enumerate(parts))
        story.append(Paragraph(s,body))

def footer(c,doc):
    c.setStrokeColor(rule)
    c.line(44,41,A4[0]-44,41)
    c.setFillColor(teal)
    c.setFont("Helvetica",8)
    c.drawString(44,27,"TRANSFORMER INHERITANCE / MODULUS 61")
    c.drawRightString(A4[0]-44,27,str(doc.page))

SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=41,bottomMargin=57,title="Fourier preference inheritance at modulus 61").build(story,onFirstPage=footer,onLaterPages=footer)
with fitz.open(pdf) as doc:
    thumbs=[]
    for page in doc:
        txt=page.get_text()
        print("page", page.number+1, len(txt)); assert len(txt)>300
        pix=page.get_pixmap(matrix=fitz.Matrix(.64,.64))
        thumbs.append(Image.frombytes("RGB",(pix.width,pix.height),pix.samples))
    tile=Image.new("RGB",(2*thumbs[0].width,((len(thumbs)+1)//2)*thumbs[0].height),"#ced5d9")
    for j,im in enumerate(thumbs):
        tile.paste(im,((j%2)*im.width,(j//2)*im.height))
    tile.save(d/"preview.png")
    print("rendered",len(doc),"pages")

e=Path("transformer_runs/e1_scale_p61_confirm")
with ZipFile(d/"Transformer_Mod61_Evidence.zip","w",ZIP_DEFLATED) as z:
    for name in ("manifest.json","result.json","provenance_audit.json","heldout_test.json","analysis.json","exploratory_g10_answer_level.json"):
        z.write(e/name,name)
    for name in ("transformer_e1_scale.py","transformer_calibration.py","audit_transformer_e1_scale.py","analyze_transformer_e1_scale.py","diagnose_transformer_p61_g10.py","report_transformer_mod61.py","render_transformer_mod61.py","TRANSFORMER_SCALING_PROTOCOL.md"):
        z.write(name,"reproduction/"+name)

