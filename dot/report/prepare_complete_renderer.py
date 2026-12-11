
from pathlib import Path
b=Path('report')
p=b/'render_updated_report.py'
s=p.read_text(encoding='utf8')
extra=(b/'complete_renderer_insert.txt').read_text(encoding='utf-8-sig')
s=s.replace("MD=NARRATIVE+'\\n\\n'+SUPP+'\\n\\n'+UPD",extra.strip())
assert 'EXTRA=' in s
s=s.replace('Fourier_Inheritance_Full_Research_Report_Updated','Fourier_Inheritance_Complete_Research_Report')
s=s.replace("    ('Seven-ratio dose response'","    ('Pareto frontier',Path('blend_sweep/Founder_Blend_Pareto.pdf'),['Measured outcomes and paired contrasts']),\n    ('Seven-ratio dose response'")
s=s.replace("and 'anchor withdrawal' in","and 'bootstrap gate' in ' '.join(' '.join(texts).split()).lower() and 'anchor withdrawal' in")
s=s.replace("for i in sorted({0,2,len(chk)-10,len(chk)-8,len(chk)-1}):","for i in sorted({0,1,*[row[2]-1 for row in toc if row[1].startswith(('11.','12.','Pareto frontier'))],len(chk)-1}):")
s=s.replace('updated-preview-','complete-preview-')
s=s.replace("print('validated',len(chk),'pages',sum(map(len,texts)),'characters')","print('validated',len(chk),'pages',sum(map(len,texts)),'characters'); print(chk.get_toc())")
(b/'render_complete_report.py').write_text(s,encoding='utf8')

