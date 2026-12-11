"""Render the shared supplement from its UTF-8 Markdown. Figures are vector PDFs."""
import html
import io
from pathlib import Path
import re

import fitz

D = Path(__file__).resolve().parent
NAME = "Fourier_Inheritance_Two_Followup_Experiments"
IN = D / (NAME + ".md")
CSS = """
body{font-family:sans-serif;font-size:10.3pt;line-height:1.33;color:#182e3b;}
h1{font-size:30pt;line-height:1.12;color:#143a4b;margin:14pt 0;}
h2{font-size:21pt;line-height:1.12;color:#143a4b;margin:10pt 0 8pt;}
h3{font-size:13pt;color:#006a70;margin:10pt 0 5pt;}
p{margin:0 0 7pt;} li{margin:3pt 0;} strong{color:#123d48;}
table{width:100%;border-collapse:collapse;font-size:9pt;margin:8pt 0 11pt;}
th{padding:5pt;background:#ecf3f3;text-align:left;}
td{padding:4pt;border:.5pt solid #bcd0d1;}
"""
def inline(s):
    s=html.escape(s)
    for pattern,tag in [(r"\*\*(.+?)\*\*","strong"),(r"\*(.+?)\*","em"),(r"\x60([^\x60]+)\x60","code")]:
        s=re.sub(pattern,rf"<{tag}>\1</{tag}>",s)
    return s

def parse(src):
    out=[]; lines=iter(src.splitlines()); s=next(lines,None)
    while s is not None:
        if not s.strip():
            s=next(lines,None); continue
        if s.startswith("|"):
            out.append("<table>")
            j=0
            while s and s.startswith("|"):
                c=[v.strip() for v in s.strip('|').split('|')]
                if not all(re.fullmatch(r"[-: ]+",v) for v in c):
                    tag="th" if j==0 else "td"; j+=1
                    out.append("<tr>"+"".join(f"<{tag}>{inline(v)}</{tag}>" for v in c)+"</tr>")
                s=next(lines,None)
            out.append("</table>"); continue
        if s.startswith("- "):
            out.append("<ul>")
            while s and s.startswith("- "):
                out.append("<li>"+inline(s[2:])+"</li>")
                s=next(lines,None)
            out.append("</ul>");continue
        h=re.match(r"^(#{1,3}) (.+)",s)
        tag=f"h{len(h[1])}" if h else "p"
        out.append(f"<{tag}>{inline(h[2] if h else s)}</{tag}>")
        s=next(lines,None)
    return "".join(out)

def run():
    import sys
    source=IN.read_text(encoding="utf-8-sig")
    buf=io.BytesIO()
    w=fitz.DocumentWriter(buf)
    page=fitz.paper_rect("a4")
    rect=fitz.Rect(55,61,page.width-55,page.height-41)
    n=0; toc=[]
    chunks=re.split(r"(?m)(?=^## )",source)
    chunks=[chunks[0]+chunks[1], *chunks[2:-2], chunks[-2]+chunks[-1]]
    chunks=[inner for block in chunks for inner in re.split(r"(?m)(?=^### What the model carries)",block) if inner.strip()]
    for chunk in chunks:
        toc.append((1,chunk.splitlines()[0].strip("# "),n+1))
        story=fitz.Story(html=parse(chunk), user_css=CSS)
        for _ in range(12):
            d=w.begin_page(page)
            more,_=story.place(rect)
            story.draw(d)
            w.end_page();n+=1
            if not more:break
        else:raise ValueError("section exceeds page budget")
    w.close()
    out=fitz.open(stream=buf.getvalue(),filetype="pdf")
    for i,p in enumerate(out):
        p.draw_line((55,45),(p.rect.width-55,45),color=(.08,.48,.49),width=1)
        p.insert_text((55,35),"FOURIER INHERITANCE  /  RESEARCH SUPPLEMENT",fontname="hebo",fontsize=8,color=(.09,.39,.43))
        p.insert_text((p.rect.width-66,p.rect.height-24),str(i+1),fontsize=8)
    for i,filepath in enumerate(sys.argv[1:],1):
        d=fitz.open(filepath)
        toc.append((1,f"Figure {i}",len(out)+1))
        out.insert_pdf(d);d.close()
    out.set_toc(toc)
    out.set_metadata({"title":"Fourier inheritance: two follow-up experiments","subject":"Teaching order and higher-order inheritance in mod-31 addition"})
    dst=D/(NAME+".pdf")
    out.save(dst,garbage=4,deflate=True)
    out.close()
    d=fitz.open(dst)
    assert len(d.get_toc())==len(toc)
    assert all(len(d[i].get_text().strip())>80 for i in range(n))
    for j in sorted({0,*[i[2]-1 for i in toc]}):
        d[j].get_pixmap(alpha=False).save(D/f"preview-{j+1:02d}.png")
    print("report verified",len(d),"pages")
if __name__=="__main__":
    run()

