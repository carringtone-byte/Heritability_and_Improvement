"""Orbit interventions on every saved endpoint, validation read-only."""
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from transformer_p31_packet_g10 import ROOT, read, load, split, label, P, digest, model_from
from transformer_p31_g10_interp import OUT
from transformer_e1 import basis, savejson

def operand(m,x,e1):
    e=m.E; q=m.q(e[-1]).view(m.heads,-1)
    def kv(table):
        k,v=m.kv(table).reshape(P+1,2,m.heads,-1).unbind(1)
        return (k*q).sum(-1)/(q.shape[-1]**.5),v
    s,v=kv(e); s1,v1=kv(e1)
    i,j=x.unbind(-1)
    weights=torch.stack([s1[i],s[j],s[-1].expand(len(x),-1)],dim=1).softmax(1)
    vv=torch.stack([v1[i],v[j],v[-1].expand(len(x),-1,-1)],dim=1)
    r=m.o((weights[...,None]*vv).sum(1).flatten(1))+e[-1]
    return m.u(r+m.b(F.relu(m.a(r))))
def run():
    torch.set_num_threads(2)
    rows=read(OUT/'mechanisms.json')['rows']; c=read(ROOT/'manifest.json'); out=[]
    audit=read(ROOT/'audit.json')['hashes']
    coords=torch.arange(P); eye=torch.eye(P)
    for root,sp in c['roots']:
        tr,x,_=split(P,sp,c['frac']); y=label(x,P)
        q=[]
        for r in rows:
            if r['root']!=root or r['stage']!='end':continue
            f=ROOT/r['path']; assert digest(f)==audit[r['path']]
            ck=load(f); m=model_from(ck,c['width'],'cpu')
            z=m(x); ztr=ck['logits']; yt=label(tr,P)
            mods=[basis(k,m.E) for k in range(1,16)]
            re=[]; im=[]
            for b in mods:
                a=ztr@b; code=b[yt]
                re.append(float((a*code).sum(-1).mean()))
                im.append(float((a[:,1]*code[:,0]-a[:,0]*code[:,1]).mean()))
            kk=r['k']; powers=np.square(re)+np.square(im)
            others=[int(j)+1 for j in np.argsort(-powers) if int(j)+1!=kk]
            alt=others[0]
            b0=z.argmax(-1)
            def sc(q,yt=y):return float((q.argmax(-1)==yt).double().mean())
            def summ(k):
                b=mods[k-1]; sub=b@(b.T@m.E[:P]); partial=z@b@b.T
                # Shift by one angular bin, not a fixed arithmetic displacement.
                h=pow(k,-1,P)
                zc=operand(m,x,torch.cat([m.E[:P]+sub.roll(-h,0)-sub,m.E[-1:]]))
                zneg=operand(m,x,torch.cat([m.E[:P]+sub.roll(h,0)-sub,m.E[-1:]]))
                return dict(shift=sc(zc,(y+h)%P),shift_relative=sc(zc,(b0+h)%P),neg=sc(zneg,(y-h)%P),unchanged=sc(zc,b0),
                            shifted_baseline=sc(z,(y+h)%P),dropout=sc(z-partial),onlyout=sc(partial),
                            dropin=sc(m(x,E=torch.cat([m.E[:P]-sub,m.E[-1:]]))))
            assert torch.allclose(operand(m,x,m.E),z,atol=2e-4,rtol=1e-5)
            q.append(dict(root=root,k=kk,g=r['g'],arm=r['arm'],acc=sc(z),alt=alt,target=summ(kk),alternative=summ(alt)))
        out.extend(q); print(root,len(out),flush=True)
    assert len(out)==410
    savejson(OUT/'rotation.json',dict(rows=out))
if __name__=='__main__':
    with torch.no_grad():run()

