"""Summarize the locked sentence-decoder test. Run only after audit and score."""
from pathlib import Path
import csv
from zipfile import ZipFile,ZIP_DEFLATED
from collections import defaultdict
import numpy as np
from transformer_p31_sentence_decoder import BASE,read,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
FIELDS=('acc','share','only','delete','shift','alt_stable','lex_delete','lex_shift','lex_alt_stable','lex_oracle','pass','strong')
def main():
    au=read(BASE/'audit.json');sc=read(BASE/'heldout.json'); assert sc['audit_sha']==sha(BASE/'audit.json')
    c=read(BASE/'manifest.json')['cfg']; rows=sc['rows']; arms=c['arms'];g=c['gens']
    assert len(rows)==len(c['seeds'])*2*(1+g*len(arms))
    roots=[x[0] for x in c['seeds']]; n=len(roots)
    boot=np.random.default_rng(65771).integers(n,size=(20000,n))
    def pick(a,j):
        r=sorted([r for r in rows if (r['g'],r['arm'])==(j,a)],key=lambda r:(r['root'],r['k']))
        assert len(r)==2*n;return r
    def vec(a,j,space,f):return np.array([r[space][f] for r in pick(a,j)],dtype=float).reshape(n,2).mean(1)
    def p(v):return f'{v.mean()*100:.1f}%'
    def ci(v):
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])*100
        return f'{v.mean()*100:+.1f} pp [{lo:+.1f}, {hi:+.1f}]'
    report=BASE/'Mod31_Sentence_Decoder_G10_Report.md'
    text=['# Mod-31 sentence decoder: ten-generation Fourier inheritance','',
          'A small, word-tokenized causal decoder predicts the next word of an arithmetic sentence. This is not a pretrained or general-purpose LLM.',
          f'{len(au["hashes"])} checkpoint files audited before the held-out evaluation. Two modes per root; {n} independent root blocks.','']
    for space in ('seen','new'):
        text+=['## '+('Untrained wording' if space=='new' else 'Seen wording, held-out operand pairs'),'',
               '| G10 arm | Full-vocab accuracy | Fourier share | Target only | Target deleted | Target rotated | Alternative stable | Lexical target rotated | Lexical target deleted | Lexical alternative stable | Readout passes | Strong passes |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for a in arms:
            rr=pick(a,g)
            text.append('| '+ ' | '.join([a]+[p(vec(a,g,space,k)) for k in ('acc','share','only','delete','shift','alt_stable','lex_shift','lex_delete','lex_alt_stable')]+[f'{sum(r[space][k] for r in rr)}/{len(rr)}' for k in ('pass','strong')])+' |')
        text+=['','Paired transport minus codec (descriptive 95% root-block bootstrap):']
        for f in ('acc','shift','lex_shift','strong'):
            text.append(f'- {f}: {ci(vec("transport",g,space,f)-vec("codec",g,space,f))}')
        text+=['','### Strong gate by generation','',
            '| Generation | '+' | '.join(arms)+' |','|---|'+'---|'*len(arms)]
        for j in range(1,g+1):text.append('| '+str(j)+' | '+' | '.join(f'{sum(q[space]["strong"] for q in pick(a,j))}/{2*n}' for a in arms)+' |')
        text.append('')
    text+=['## Channel audit','']
    for a in ['transport','guided','codec','shuffled']:
        z=[r for r in rows if r['arm']==a and r['g']>0]
        text.append(f'- {a}: immediate-parent codec inferred the intended mode in {sum(r["source_mode"]==r["k"] for r in z)}/{len(z)} handoffs.')
    text+=['','The transport arm imposes a learned-from-parent lexical subspace during optimization and augments train examples using its parent-derived Fourier kernel. No test-time modules or weight copies are used. This is a designed inheritance channel, not spontaneous preservation by ordinary distillation. The positionless arithmetic decoder does not test syntactic understanding. See the protocol for exact gates and controls.','',
           '![Generation trajectories](Sentence_Decoder_G10.png)','']
    report.write_text('\n'.join(text),encoding='utf-8')
    fig,ax=plt.subplots(2,3,figsize=(12,6.6),layout='constrained')
    for row,space in enumerate(('seen','new')):
        for col,(f,title) in enumerate((('acc','Accuracy'),('shift','Readout phase steering'),('lex_shift','Lexical phase steering'))):
            for a in arms:
                y=[vec(a,j,space,f) for j in range(1,g+1)]
                lo,hi=np.stack([np.quantile(v[boot].mean(1),[.025,.975]) for v in y]).T
                trace,=ax[row,col].plot(range(1,g+1),np.mean(y,axis=1),'.-',label=a)
                ax[row,col].fill_between(range(1,g+1),lo,hi,color=trace.get_color(),alpha=.1)
            ax[row,col].set(ylim=(0,1.04),xlabel='Generation',title=title+' / '+space)
    ax[1,0].legend(fontsize=8);fig.savefig(BASE/'Sentence_Decoder_G10.png',dpi=150)
    with (BASE/'per_lineage.csv').open('w',newline='',encoding='utf8') as f:
        ww=csv.writer(f);ww.writerow(['root','mode','g','arm','codec_mode','wording',*FIELDS])
        for r in rows:
            for s in ('seen','new'):ww.writerow([r['root'],r['k'],r['g'],r['arm'],r['source_mode'],s,*[r[s][k] for k in FIELDS]])
    zpath=BASE/'Mod31_Sentence_Decoder_G10_Evidence.zip'
    with ZipFile(zpath,'w',ZIP_DEFLATED) as z:
        for name in (report.name,'Sentence_Decoder_G10.png','per_lineage.csv','manifest.json','audit.json','heldout.json'):z.write(BASE/name,name)
        for name in ('TRANSFORMER_P31_SENTENCE_PROTOCOL.md','transformer_p31_sentence_decoder.py','report_transformer_p31_sentence_decoder.py','run_transformer_p31_sentence_decoder.ps1','transformer_calibration.py','transformer_e1.py'):z.write(D/name,'code/'+name)
    with ZipFile(zpath) as z:assert z.testzip() is None and z.read(report.name)==report.read_bytes()
    print(report)
if __name__=='__main__':main()

