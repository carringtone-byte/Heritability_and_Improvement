"""Summarize E1 paired-root uncertainty; the root is the resampling unit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def boot(x,seed):
    x=np.asarray(x,dtype=float);rng=np.random.default_rng(seed)
    point=x.mean();bs=x[rng.integers(0,len(x),(20000,len(x)))].mean(axis=1)
    return [float(point),*map(float,np.quantile(bs,[.025,.975]))]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','locked']);ap.add_argument('--tag');o=ap.parse_args()
    assert o.tag is None or (o.stage=='dev' and o.tag.isalnum())
    dst=D/'transformer_runs'/('e1_'+o.stage+('_'+o.tag if o.tag else '')); f=dst/'result.json';d=json.loads(f.read_bytes())
    assert d['locked_test']==(o.stage=='locked')
    manifest=json.loads((dst/'manifest.json').read_bytes())
    verify=[]
    for r in d['roots']:
        root=dst/str(r['root'])
        for key,row in r['founders'].items():
            verify.append((root/f'founder_{key}.pt',row['sha256']))
        for g,arms in enumerate(r['generations'],1):
            verify.extend((root/f'g{g:02d}_{key}.pt',row['sha256']) for key,row in arms.items())
    for f0,s in verify:
        assert hashlib.sha256(f0.read_bytes()).hexdigest()==s
    tr=[]
    for g,end in enumerate(d['endpoints']):
        r=[r['generations'][g] for r in d['roots']]
        of=lambda a,m:[v[a]['score'][m] for v in r]
        des={}
        for rec in ['spectral','causal']:
            des[rec]=boot(end[rec+'_paired'],729121+g)
            for name in ['soft','replay','shuffle']:
                vals=[.5*(v[name+'1']['score'][rec]-v[name+'7']['score'][rec]) for v in r]
                des[rec+'_'+name]=boot(vals,829121+g)
        tr.append(dict(g=g+1,metrics=des,accuracy={a:boot(of(a,'accuracy'),99071+g) for a in r[0]}))
    eligible=all(r['founder_gate'] for r in d['roots'])
    last=d['endpoints'][-1]
    meets=eligible and last['g']==10 and last['soft_min_accuracy']>=.9-1e-7 and all(np.mean(last[k+'_paired'])>=.10 and min(last[k+'_paired'])>0 for k in ('spectral','causal'))
    result=dict(stage=o.stage,source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),roots=len(d['roots']),
                checkpoints_verified=len(verify),founder_competence=eligible,sustained_gate=bool(meets),trajectory=tr)
    (dst/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('checkpoints',len(verify),'founders eligible',eligible,'sustained gate',meets,flush=True)
if __name__=='__main__':main()
