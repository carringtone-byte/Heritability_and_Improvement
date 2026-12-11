"""Full validation-rank and Fourier error-scale audit of arithmetic-only archive."""
from collections import defaultdict
import json,math
import numpy as np
import torch
from transformer_numeric_causal_census import BASE,OUT,ArithmeticTransformer,split,sha,subset,label,forpart,compose,best_modes
from report_transformer_numeric_causal_census import interval
from pathlib import Path

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    registry=[json.loads(s) for s in (OUT/'numeric_full.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[]
    for i,r in enumerate(q for q in registry if q['arm']=='arithmetic'):
        p=r['p'];w=BASE/r['path'];assert sha(w)==r['sha256']
        m0=torch.load(w,map_location='cpu',weights_only=True)['model']
        m=ArithmeticTransformer(p,m0['E'].shape[1],4,'relu').eval();m.load_state_dict(m0)
        tr,va,_=split(p,r['split'],r['fraction'])
        tt=subset(tr,r['split']+8021,1536)
        ordered=best_modes(m(tt),label(tt,p),p)[:5]; k=ordered[0]
        y=label(va,p)
        perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(r['split']+989217))
        def analyze(x,y,perm=None):
            floats=['ce','reciprocal_rank','percentile_rank','phase_cos_native','phase_cos_fft']
            sums={f:0. for f in floats}
            ks=[1,2,5,10,20,50]
            tops={'top'+str(j):0 for j in ks if j<=p}
            for q in range(0,len(x),1024):
                ix=slice(q,q+1024);z=m(x[ix]); yy=(y if perm is None else y[perm])[ix]
                answer=z.argmax(1)
                truth=z.gather(1,yy[:,None])
                rank=1+(z>truth).sum(1)+.5*((z==truth).sum(1)-1)
                f=torch.fft.rfft(z,dim=-1)
                delta=2*math.pi/p*k*(answer-yy)
                good=2*math.pi/p*k*yy
                phase=(f[:,k]*torch.exp(1j*good)).real/f[:,k].abs().clamp_min(1e-10)
                for key,u in zip(floats,[torch.logsumexp(z,1)-truth[:,0],1/rank,1-(rank-1)/(p-1),torch.cos(delta),phase]):
                    sums[key]+=float(u.double().sum())
                for key in tops:tops[key]+=int((rank<=int(key[3:])).sum())
            return {name:v/len(x) for name,v in (sums|tops).items()}
        val=analyze(va,y); null=analyze(va,y,perm);train=analyze(tt,label(tt,p))
        row={f:r[f] for f in ['family','p','root','split','generation','path','sha256']}|dict(n=len(y),n_train=len(tt),strongest_mode=k,other_train_modes=ordered[1:],
              validation=val,validation_label_shuffle=null,train_sample=train)
        rows.append(row)
        print(i+1,r['p'],r['generation'],round(val['top1'],5),flush=True)
    (OUT/'numeric_full_validation_rank.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    lines=['# Scale audit: where is the answer ranked when top-1 collapses?','',
      'Recomputed original validation **in full** for all 63 arithmetic-only checkpoints (six moduli with three roots and three snapshot times, plus the separate mod-251 duration extension). No test inputs, no retraining. Train sample of up to 1,536 fixed rows per root. Training-sample strongest harmonic selected by centered, answer-aligned spectral coherence; no validation mode selection.',
      '',
      'A seed-fixed permutation of validation labels preserves all model outputs and marginal label frequencies. Rank averages output ties. The circular cosine measures the geodesic proximity of the top-1 error in the train-selected harmonic, not correctness. True class top-k rate and normalized CE distinguish a partially learned ranking from a uniformly flat model.',
      '',
      '| Mod / budget | Train top1 | Val top1 | Val top5 | Val top20 | Shuffled top20 | CE improvement over uniform | Circular proximity | Shuffled circular proximity |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    frac=lambda a: f'{a*100:.2f}%'
    def calc(q,g,p):
        return [float(np.mean(k)) for k in zip(*[[r['train_sample']['top1'],r['validation']['top1'],r['validation']['top5'],r['validation']['top20'],
                 r['validation_label_shuffle']['top20'],(math.log(p)-r['validation']['ce'])/math.log(p),r['validation']['phase_cos_native'],r['validation_label_shuffle']['phase_cos_native']] for r in q])]
    for p in [31,61,127,251,499,997]:
        for g in ([6000,12000] if p==251 else [6000]):
            q=[r for r in rows if r['p']==p and r['generation']==g and (g!=6000 or not r['family'].endswith('12k'))]
            assert len(q)==3
            v=calc(q,g,p)
            lines.append(f'| {p} / {g} | '+' | '.join([*[frac(x) for x in v[:6]],*[f'{x:.3f}' for x in v[6:]]])+' |')
    lines.extend(['','### Paired high-modulus deviations from shuffled labels',''])
    for p in [251,499,997]:
        q=[r for r in rows if r['p']==p and r['generation']==6000 and not r['family'].endswith('12k')]
        for metric in ['top20','ce','phase_cos_native','phase_cos_fft']:
            block=[r['validation'][metric]-r['validation_label_shuffle'][metric] for r in q]
            mu,lo,hi=interval(block)
            lines.append(f'- Mod {p}, {metric}: {mu:+.4f} [{lo:+.4f}, {hi:+.4f}], roots {", ".join(f"{u:+.4f}" for u in block)}.')
    lines.extend(['','With three seeds these root-bootstrap intervals describe this archive; they are not a universal scale law. Low top1 does not imply a memorization regime; inspect the training score and validation rank. A higher correct-label rank can occur with no usable causal inheritance.',''])
    (OUT/'Numeric_Scaling_Validation_Rank.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)
if __name__=='__main__':main()

