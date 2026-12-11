"""Multi-band interventions: which frequencies together implement a counterfactual sum?"""
import torch
import numpy as np
from transformer_p31_g10_rotation import operand
from transformer_p31_g10_interp import OUT
from transformer_p31_packet_g10 import ROOT, read, load, split, label, P, digest, model_from
from transformer_e1 import basis,savejson
def run():
    torch.set_num_threads(2)
    rows=read(OUT/'rotation.json')['rows']; c=read(ROOT/'manifest.json')
    paths={(r['root'],r['k'],r['g'],r['arm']):r['path'] for r in read(OUT/'mechanisms.json')['rows'] if r['stage']=='end'}
    audit=read(ROOT/'audit.json')['hashes'];out=[]
    for root,sp in c['roots']:
        tr,x,_=split(P,sp,c['frac']); y=label(x,P)
        for r in rows:
            if r['root']!=root or r['g'] not in (0,10):continue
            rel=paths[r['root'],r['k'],r['g'],r['arm']]
            f=ROOT/rel; assert digest(f)==audit[rel]; ck=load(f); m=model_from(ck,c['width'],'cpu')
            e=m.E[:P]; B=[basis(j,m.E) for j in range(1,16)]; comps=torch.stack([b@(b.T@e) for b in B])
            center=e.mean(0); assert torch.allclose(center+comps.sum(0),e,atol=1e-5,rtol=1e-5)
            z=m(x); base=z.argmax(-1)
            # Ranking uses the saved train-only phase-aligned output harmonics.
            yt=label(tr,P); p=[]
            for b in B:
                u=ck['logits']@b; t=b[yt]
                p.append(((u*t).sum(-1).mean().square()+((u[:,1]*t[:,0]-u[:,0]*t[:,1]).mean()).square()).item())
            ranks=np.argsort(-np.array(p)).tolist()
            rng=np.random.default_rng(root)
            rnd=[rng.permutation(15).tolist() for _ in range(16)]
            d=3; new=(y+d)%P
            ref=m(torch.stack([(x[:,0]+d)%P,x[:,1]],dim=1))
            def test(idx):
                delta=(comps[idx].roll(-d,1)-comps[idx]).sum(0)
                q=operand(m,x,torch.cat([e+delta,m.E[-1:]]))
                if len(idx)==15:assert torch.allclose(q,ref,atol=3e-4,rtol=5e-5)
                b=q.argmax(-1); return np.array([(b==new).float().mean(),(b==(base+d)%P).float().mean(),(b==base).float().mean()])
            fields={}
            for n in (1,2,3,5,8,15):
                fields[str(n)]=dict(top=test(ranks[:n]).tolist(),random=np.stack([test(ids[:n]) for ids in rnd]).mean(0).tolist())
            out.append(dict(root=root,g=r['g'],k=r['k'],arm=r['arm'],rank=[i+1 for i in ranks],curve=fields))
    assert len(out)==50
    savejson(OUT/'multiband.json',dict(rows=out))
if __name__=='__main__':
    with torch.no_grad():run()

