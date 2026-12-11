"""Render the six-hour Transformer report PDF and a contact sheet."""
from pathlib import Path
from html import escape
import re
import fitz
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, SimpleDocTemplate
from reportlab.platypus import Image as Figure

D=Path("transformer_runs/sixhour_final_report")
md=D/"Transformer_RSI_Six_Hour_Report.md"
pdf=md.with_suffix(".pdf")
ink=colors.HexColor("#132539")
teal=colors.HexColor("#126B62")
rule=colors.HexColor("#DCE7ED")
body=ParagraphStyle("body",fontName="Helvetica",fontSize=10,leading=13.6,textColor=ink,spaceAfter=8)
title=ParagraphStyle("title",parent=body,fontName="Helvetica-Bold",fontSize=27,leading=30,spaceAfter=14)
heading=ParagraphStyle("heading",parent=body,fontName="Helvetica-Bold",fontSize=14,leading=17,textColor=teal,spaceBefore=12,keepWithNext=True)
cell=ParagraphStyle("cell",parent=body,fontSize=8.2,leading=11,spaceAfter=0)
head=ParagraphStyle("head",parent=cell,fontName="Helvetica-Bold",textColor=colors.white)
caption=ParagraphStyle("caption",parent=cell,fontSize=8.5,textColor=teal,spaceBefore=4,keepWithNext=True)
W=A4[0]-102
story=[]
lines=md.read_text(encoding="utf8").splitlines()
i=0
while i<len(lines):
    s=lines[i]; i+=1
    if s.startswith("|"):
        raw=[]
        while True:
            cells=[v.strip() for v in s.strip("|").split("|")]
            if not all(c and set(c)=={"-"} for c in cells):
                raw.append(cells)
            if i>=len(lines) or not lines[i].startswith("|"):
                break
            s=lines[i]; i+=1
        n=len(raw[0])
        assert all(len(r)==n for r in raw)
        first=raw[0][0]
        fractions={"Modulus":([.12,.22,.22,.44] if n==4 else [.14,.44,.42]),
                   "Policy":[.23,.155,.155,.155,.155,.15]}.get(first,[1/n]*n)
        assert len(fractions)==n
        tab=Table([[Paragraph(escape(c),head if j==0 else cell) for c in r]
                   for j,r in enumerate(raw)],colWidths=[W*f for f in fractions],repeatRows=1)
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),teal),
                                 ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F0F6F6")]),
                                 ("VALIGN",(0,0),(-1,-1),"TOP"),
                                 ("TOPPADDING",(0,0),(-1,-1),5),
                                 ("BOTTOMPADDING",(0,0),(-1,-1),5)]))
        story += [tab,Spacer(1,9)]
    elif s.startswith("# "):
        story.append(Paragraph(escape(s[2:]),title))
    elif s.startswith("## "):
        story.append(Paragraph(escape(s[3:]),heading))
    elif m:=re.fullmatch(r"!\[([^]]+)\]\(([^)]+)\)",s):
        w,h=Image.open(D/m[2]).size
        width=min(W,290*w/h)
        story += [Paragraph(escape(m[1]),caption),Figure(str(D/m[2]),width=width,height=width*h/w),Spacer(1,8)]
    elif s:
        story.append(Paragraph(escape(s),body))

def footer(c,doc):
    c.setStrokeColor(rule)
    c.line(45,41,A4[0]-45,41)
    c.setFillColor(teal)
    c.setFont("Helvetica",8)
    c.drawString(45,27,"FOURIER PREFERENCE INHERITANCE  /  TRANSFORMER PILOT")
    c.drawRightString(A4[0]-45,27,str(doc.page))

SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=44,bottomMargin=56,
                  title="Fourier preference inheritance in Transformers").build(
                  story,onFirstPage=footer,onLaterPages=footer)
with fitz.open(pdf) as doc:
    thumbs=[]
    for pg in doc:
        assert pg.get_text().strip() and "E5_common_start.png" not in pg.get_text()
        pix=pg.get_pixmap(matrix=fitz.Matrix(.62,.62))
        thumbs.append(Image.frombytes("RGB",(pix.width,pix.height),pix.samples))
    cols=3
    w,h=thumbs[0].size
    tile=Image.new("RGB",(cols*w,((len(thumbs)+cols-1)//cols)*h),"#DCE7ED")
    for j,im in enumerate(thumbs):
        tile.paste(im,((j%cols)*w,(j//cols)*h))
    tile.save(D/"preview.png")
    print(f"{len(thumbs)} verified pages")
