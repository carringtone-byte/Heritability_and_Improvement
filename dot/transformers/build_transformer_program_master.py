from pathlib import Path
import csv,hashlib,json,re,shutil,zipfile
import assemble_transformer_mechanistic_audit as renderer

ROOT=Path(__file__).resolve().parent
D=ROOT/'transformer_runs'/'transformer_program_master'
ref=[
 ('A','Arithmetic calibration','TRANSFORMER_CALIBRATION_RESULTS.md'),
 ('B','Original numeric mod-31 inheritance, corrected','transformer_runs/e1_mod31_report_corrected/Transformer_Mod31_Inheritance_Report_Corrected.md'),
 ('C','Locked numeric mod-61 replication','transformer_runs/e1_scale_p61_report/Transformer_Mod61_Inheritance_Report.md'),
 ('D','Six-hour ladder: recipe search, blends, Pareto and common-start updater','transformer_runs/sixhour_final_report/Transformer_RSI_Six_Hour_Report.md'),
 ('E','Fixed-budget arithmetic scaling and audit','transformer_runs/arithmetic_scaling_report/TRANSFORMER_ARITHMETIC_SCALING.md'),
 ('F','Phase precision and competing logits at short budget','transformer_runs/e5_failure_interp/Transformer_E5_Failure_Analysis.md'),
 ('G','Mod-31 packet dose and training duration','transformer_runs/p31_dose_duration/Transformer_Mod31_Dose_Duration_Report.md'),
 ('H','Mod-31 equal-exposure scheduling','transformer_runs/p31_packet_timing/Transformer_Mod31_Packet_Timing_Report.md'),
 ('I','Mod-31 numeric packet lineages through G10','transformer_runs/p31_packet_g10/Transformer_Mod31_Packet_G10_Report.md'),
 ('J','Numeric sender failure, replacement circuits and rescue attempts','transformer_runs/p31_packet_g10_interp/Transformer_Mod31_G10_Mechanistic_Report.md'),
 ('K','Sentence decoder: locked G10 held-out confirmation','transformer_runs/p31_sentence_decoder_v4/Mod31_Sentence_Decoder_G10_Report.md'),
 ('L','Post-hoc causal census, phase lineage, repair and numeric supplements','transformer_runs/transformer_full_interp/Transformer_Mechanistic_Audit.md'),
]
protocols=['TRANSFORMER_REPLICATION_PLAN.md','TRANSFORMER_E1_LOCK.md','TRANSFORMER_SCALING_PROTOCOL.md','TRANSFORMER_E2_DEVELOPMENT_PLAN.md','TRANSFORMER_SIX_HOUR_PLAN.md','TRANSFORMER_SIX_HOUR_E3_PROTOCOL.md','TRANSFORMER_SIX_HOUR_E5_PROTOCOL.md','TRANSFORMER_P31_DOSE_DURATION_PROTOCOL.md','TRANSFORMER_P31_PACKET_TIMING_PROTOCOL.md','TRANSFORMER_P31_PACKET_G10_PROTOCOL.md','TRANSFORMER_P31_SENTENCE_PROTOCOL.md']
sources=[];assets={}
def read(path):return path.read_text(encoding='utf-8-sig').replace('\uFFFD','')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def asset(src):
    key=src.resolve()
    if key in assets:return assets[key]
    assert key.is_relative_to(ROOT)
    slug=hashlib.sha256(key.relative_to(ROOT).as_posix().encode()).hexdigest()[:8]
    out=D/'figures'/(slug+'_'+key.name)
    out.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(key,out);assets[key]=out.relative_to(D).as_posix()
    return assets[key]
def copyfigs(ch,path):
    def sub(m):
        alt,loc=m.groups()
        u=(path.parent/loc).resolve()
        if not u.is_file():return m.group(0)
        return f'![{alt}]({asset(u)})'
    return re.sub(r'!\[([^\]]*)\]\(([^)]+)\)',sub,ch)
def norm(ch,label):
    lines=ch.splitlines()
    first=next((i for i,l in enumerate(lines) if l.startswith('# ')),None)
    if first is not None:lines.pop(first)
    return '\n'.join(re.sub(r'^(#{1,4}) ',r'#\1 ',l) if l.startswith(('# ','## ','### ','#### ')) else l for l in lines)
def run():
    d0=read(D/'SYNTHESIS.md')
    assert 'A packet is not a mechanism' in d0 and '35cc' not in d0
    assert len(d0)>30000
    fig_set=[
        ('Original held-out trajectory: arithmetic and inherited preference','transformer_runs/p31_packet_g10/Packet_G10.png'),
        ('Sender failure: outgoing confidence and wrong-answer structure','transformer_runs/p31_packet_g10_interp/Fig1_packet_decay.png'),
        ('Cross-generation packet, readout, and causal measures','transformer_runs/transformer_full_interp/06_Fourier_signal_flow.png'),
        ('Phase pulse persists and a targeted edit restores arithmetic','transformer_runs/transformer_full_interp/08_Phase_pulse_and_repair.png'),
        ('Numeric scaling: partial computation before top-1','transformer_runs/transformer_full_interp/numeric/Numeric_Shortlist_Phase_Interventions.png'),
    ]
    d0+='\n\n## Key figures\n\n'
    for c,rel in fig_set:d0+=f'![{c}]({asset(ROOT/rel)})\n\n'
    d0+='\n\n## Evidence appendix index\n\n| Appendix | Source report |\n|---|---|\n'+''.join(f'| {name} | {title} |\n' for name,title,rel in ref)
    appendix=[];seen_imgs=set(assets.values())
    for label,title,rel in ref:
        src=ROOT/rel
        text=norm(copyfigs(read(src),src),label)
        # A duplicate figure is kept in the portable bundle, but shown only at its first
        # location in the report so the synthesis and appendix do not repeat large pages.
        def dedup(m):
            f=m[2]
            if f not in seen_imgs:seen_imgs.add(f);return m[0]
            return '*Figure reproduced above: '+m[1]+'.*'
        text=re.sub(r'!\[([^\]]*)\]\((figures/[^)]+)\)',dedup,text)
        appendix.append(f'\n\n## Appendix {label} · {title}\n\n'+text.strip())
        sources.append((label,title,rel,sha(src),src.stat().st_size))
    for pp in protocols:
        f=ROOT/pp
        assert f.is_file(),f
        sources.append(('Protocol',pp,pp,sha(f),f.stat().st_size))
    dest=D/'Transformer_Program_Master_Report.md';dest.write_text(d0+''.join(appendix)+'\n',encoding='utf-8')
    for p in sorted(D.glob('figures/*.png')):
        assert p.stat().st_size>0
    with (D/'SOURCE_LEDGER.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.writer(h);w.writerow(('Appendix','Title','Repository-relative source','SHA256','Bytes'));w.writerows(sources)
    renderer.D=D
    renderer.pdf(dest.read_text(encoding='utf-8'),D/'Transformer_Program_Master_Report.pdf',title='Transformer program: what survives a generation?',running_head='RSI_dot   /   Transformer program   /   complete research report')
    with zipfile.ZipFile(D/'Transformer_Program_Master_Companion.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        hmm={}
        def write(src,name):
            z.write(src,name);hmm[name]=sha(src)
        write(dest,dest.name);write(D/'SOURCE_LEDGER.csv','SOURCE_LEDGER.csv')
        for label,title,rel,digest,bytes0 in sources:write(ROOT/rel,'source_reports/'+rel)
        for x in assets.values():write(D/x,x)
        for name in ('build_transformer_program_master.py','assemble_transformer_mechanistic_audit.py'):
            write(ROOT/name,'source/'+name)
        write(D/'SYNTHESIS.md','source/SYNTHESIS.md')
        z.writestr('FILE_SHA256.json',json.dumps(hmm,indent=2))
    print(dest, len(assets), len(sources))
if __name__=='__main__':run()

