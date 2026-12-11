from pathlib import Path
import fitz,hashlib,zipfile,json
from PIL import Image,ImageDraw
D=Path('transformer_runs/transformer_full_interp')
P=D/'Transformer_Mechanistic_Audit.pdf'
Z=D/'Transformer_Mechanistic_Audit_Evidence.zip'
raw=(D/'Transformer_Mechanistic_Audit.md').read_text(encoding='utf-8')
assert all(key in raw for key in ('Q8.', 'Flow of the Fourier signal over generations','Repairing the inherited answer offset','Numeric Transformer causal census','phase-alignment','Executive summary')) or all(key in raw for key in ('Q8.', 'Flow of the Fourier signal over generations','Repairing the inherited answer offset','Numeric Transformer causal census','Executive summary'))
assert 'NaN%' not in raw and 'nan%' not in raw
with zipfile.ZipFile(Z) as h:
    assert h.testzip() is None
    names=h.namelist()
    assert len(set(names))==len(names)
    assert all(not i.endswith('.pt') for i in names)
    dg=json.loads(h.read('MANIFEST_SHA256.json'))
    dby={k.replace('\\','/').removeprefix('transformer_runs/transformer_full_interp/'):v for k,v in dg.items()}
    for n in names:
        if n=='MANIFEST_SHA256.json':continue
        key=n.removeprefix('source/')
        assert hashlib.sha256(h.read(n)).hexdigest()==dby[key],key
    print('ZIP files',len(names), 'verified bytes',Z.stat().st_size)
with fitz.open(P) as pdf:
    print('PDF pages',len(pdf))
    for q in range(0,len(pdf),8):
        im=Image.new('RGB',(1056,4*205),'#e5eded'); dr=ImageDraw.Draw(im)
        for i,pp in enumerate(pdf[q:q+8]):
            ext=pp.get_text()
            pix=pp.get_pixmap(matrix=fitz.Matrix(.52,.52),alpha=False)
            v=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
            v.thumbnail((506,178))
            x=15+(i%2)*526;y=10+(i//2)*205
            im.paste(v,(x,y));dr.text((x,y+181),f'Page {q+i+1} | {len(ext)} chars',fill='#102020')
        im.save(D/f'_proof_{q//8+1}.png')
    print('PDF pages rendered, including all figure pages')

