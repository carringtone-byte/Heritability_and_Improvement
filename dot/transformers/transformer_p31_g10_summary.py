import numpy as np
from collections import Counter
from transformer_p31_g10_interp import OUT
from transformer_p31_packet_g10 import read,ARMS
R=read(OUT/'mechanisms.json')['rows']; roots=sorted({r['root'] for r in R})
def pick(g,a,s):
    if s=='prefix' and g==1 and a in ARMS[:3]:a='early_live'
    return sorted([r for r in R if (r['g'],r['arm'],r['stage'])==(g,a,s)],key=lambda r:(r['root'],r['k']))
def get(row,key):
    for k in key.split('.'):
        row=row[int(k)] if type(row)==list else row[k]
    return row
def vec(rows,key):return np.array([get(r,key) for r in rows])
def mean(rows,key):return vec(rows,key).mean()
def paired(v):
    a=np.array(v).reshape(5,2).mean(1)
    ids=np.random.default_rng(19854).integers(5,size=(20000,5))
    return [float(a.mean()),*[float(x) for x in np.quantile(a[ids].mean(1),[.025,.975])],a.tolist()]
if __name__=='__main__':
    fields='out_packet.wrong_mass out_packet.target_wrong out_packet.target_conditional dev.spectral dev.causal dev.acc circuit.target_only circuit.drop_target circuit.phasefix circuit.overwrite_to_shift'.split()
    print(fields)
    for a in ('founder',*ARMS):
        for g in ([0] if a=='founder' else [1,2,3,5,10]):
            for s in (['end'] if g==0 else ['prefix','end']):
                rr=pick(g,a,s); print(a,g,s,*[round(mean(rr,k),4) for k in fields])
    for a in ARMS:
        rr=pick(10,a,'end')
        print(a,'dominants',Counter(r['circuit']['dominant'] for r in rr),'top input',Counter(r['circuit']['top_input'] for r in rr),'target dominant',sum(r['circuit']['dominant']==r['k'] for r in rr),'target input',sum(r['circuit']['top_input']==r['k'] for r in rr),
              'target input power',mean(rr,'circuit.target_input_power'),'target output power',mean(rr,'circuit.target_power'),
              'skip/mlp re',mean(rr,'circuit.additive_re.0'),mean(rr,'circuit.additive_re.1'))
        print([(r['root'],r['k'],round(r['dev']['acc'],2),round(r['dev']['causal'],2),r['circuit']['dominant'],r['circuit']['top_input']) for r in rr])
    for g in (1,2,5,10):
        for a in ARMS[:3]:
            pre=pick(g,a,'prefix');end=pick(g,a,'end')
            print('delta',a,g,{f:paired(vec(end,f)-vec(pre,f)) for f in ('dev.acc','dev.spectral','dev.causal','out_packet.target_wrong')})

