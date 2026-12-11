"""Frequency-selective neuron lesions, ranked on train and evaluated on validation."""
import numpy as np
import torch
from torch.nn import functional as F
from transformer_p31_packet_g10 import ROOT,read,load,split,label,P,digest,model_from
from transformer_p31_g10_interp import OUT,forward_parts
from transformer_e1 import basis,savejson
def run():
    torch.set_num_threads(2); rows=read(OUT/'mechanisms.json')['rows'];c=read(ROOT/'manifest.json')
    audit=read(ROOT/'audit.json')['hashes'];out=[]
    for root,sp in c['roots']:
        tr,x,_=split(P,sp,c['frac']);y=label(x,P); yt=label(tr,P)
        for r in rows:
            if (r['root']!=root or r['stage']!='end' or r['g'] not in [0,1,2,10]):continue
            f=ROOT/r['path'];assert digest(f)==audit[r['path']]
            m=model_from(load(f),c['width'],'cpu')
            pre=forward_parts(m,tr)[1];at=F.relu(m.a(pre))
            pv=forward_parts(m,x)[1];av=F.relu(m.a(pv))
            w=m.u.weight@m.b.weight
            z=m.u(pv)+av@w.T; assert torch.allclose(z,m(x),atol=1e-4,rtol=1e-5)
            def profile(k):
                b=basis(k,w);q=b[yt]; proj=w.T@b
                s=(at.T@q/len(tr)*proj).sum(-1)
                return s
            k=r['k']; target=profile(k)
            rest=[(j,profile(j)) for j in range(1,16) if j!=k]
            alt,other=max(rest,key=lambda t: float(t[1].sum().abs()))
            idx_t=target.abs().argsort(descending=True);idx_o=other.abs().argsort(descending=True)
            G=torch.Generator().manual_seed(1231+root)
            idx_r=[torch.randperm(len(target),generator=G) for _ in range(12)]
            def meas(q):
                S=[]
                for j in [k,alt]:
                    b=basis(j,q); S.append(float(((q@b)*b[y]).sum(-1).mean()))
                return [float((q.argmax(-1)==y).float().mean()),float(F.cross_entropy(q,y)),*S]
            baseline=meas(z)
            def ab(idx,n):
                return np.array(meas(z-av[:,idx[:n]]@w[:,idx[:n]].T))
            doses={}
            for n in (8,24,48):
                doses[str(n)]=dict(target=ab(idx_t,n).tolist(),other=ab(idx_o,n).tolist(),
                     random=np.stack([ab(i,n) for i in idx_r]).mean(0).tolist(),
                     overlap=len(set(idx_t[:n].tolist())&set(idx_o[:n].tolist())))
            out.append(dict(root=root,g=r['g'],k=k,arm=r['arm'],alt=alt,baseline=baseline,doses=doses))
        print(root,len(out),flush=True)
    assert len(out)==130
    savejson(OUT/'neurons.json',dict(rows=out))
if __name__=='__main__':
    with torch.no_grad():run()

