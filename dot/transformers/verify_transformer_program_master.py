from pathlib import Path
from PIL import Image,ImageDraw
import fitz,zipfile,hashlib,json,re
D=Path('transformer_runs/transformer_program_master')
f=D/'Transformer_Program_Master_Report.pdf'
m=(D/'Transformer_Program_Master_Report.md').read_text(encoding='utf-8')
required=['## 1. Read this first','## 10. Reproducibility','## Appendix A','## Appendix L','95.7% true validation accuracy','97.5%','98.71%','28.79%']
assert all(x in m for x in required),[x for x in required if x not in m]
with zipfile.ZipFile(D/'Transformer_Program_Master_Companion.zip') as z:
    assert z.testzip() is None
    for n,v in json.loads(z.read('FILE_SHA256.json')).items():assert hashlib.sha256(z.read(n)).hexdigest()==v,n
    assert len(set(z.namelist()))==len(z.namelist())
    print('Archive:',len(z.namelist()),'members')
imgs=[p for p in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',m)]
assert all((D/p).is_file() for p in imgs),[p for p in imgs if not (D/p).is_file()]
chap=[line[3:] for line in m.splitlines() if re.match(r'^## (?:\d+\.|Appendix [A-L]\b|Key figures|Evidence appendix index)',line)]
def canonical(s):return ' '.join(s.split())
with fitz.open(f) as pdf:
    txt=[canonical(p.get_text()) for p in pdf]
    toc=[[1,'Title and abstract',1]]
    for i in chap:
        hits=[j+1 for j,t in enumerate(txt) if canonical(i) in t]
        if hits:toc.append([1,i,hits[0]])
    toc.sort(key=lambda x:x[-1])
    pdf.set_toc(toc);pdf.saveIncr()
    no_text=[p+1 for p,t in enumerate(txt) if len(t)<80 and not pdf[p].get_images()]
    assert not no_text,no_text
    print('PDF',len(pdf),'pages, bookmarks',len(toc),'; Markdown image mentions:',len(imgs))
    for base in range(0,len(pdf),16):
        sheet=Image.new('RGB',(1240,910),'#EDF4F5');d=ImageDraw.Draw(sheet)
        for i in range(min(16,len(pdf)-base)):
            p=pdf[base+i];pix=p.get_pixmap(matrix=fitz.Matrix(.40,.40),alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            im.thumbnail((290,195));x=12+(i%4)*308;y=7+(i//4)*226
            sheet.paste(im,(x,y));d.text((x,y+199),f'Page {base+i+1}',fill='#163842')
        sheet.save(D/f'proof_{base//16+1}.png')
print('Approved file sizes:',*[x.stat().st_size for x in D.glob('Transformer_Program_Master*')])

