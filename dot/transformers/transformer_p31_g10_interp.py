"""Post-hoc mechanistic diagnosis; fixed weights, train/dev only."""
import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformer_p31_packet_g10 import ROOT, CFG, ARMS, MODES, roster, read, load, path, stats, split, label, design, P, T, digest, model_from
from transformer_e1 import basis, savejson

OUT=ROOT.with_name('p31_packet_g10_interp')
B=None
def fs(z):
    return torch.stack([z.double()@b for b in B],dim=1)
def align(z,y):
    a=fs(z); q=B[:,y].permute(1,0,2); u=q*(P/2)**.5
    re=(a*u).sum(-1); im=(a[:,:,1]*u[:,:,0]-a[:,:,0]*u[:,:,1])
    return a,re,im
def accuracy(z,y):return float((z.argmax(-1)==y).double().mean())
def ce(z,y):return float(F.cross_entropy(z.double(),y))
def summ(z,y):
    a,re,im=align(z,y); coh=re.mean(0).square()+im.mean(0).square()
    k=int(coh.argmax())+1
    return re,im,coh,k
def packet(q,y,k):
    q=q.double()
    i=torch.arange(len(y)); corr=q[i,y]; wrong=q.clone(); wrong[i,y]=0
    norm=wrong/wrong.sum(1,keepdim=True)
    # Exact uniform-wrong/null score is 0 for any nonzero-frequency contrast.
    delta=(y[:,None]-torch.arange(P)[None,:])*2*torch.pi/P
    j=7 if k==1 else 1
    v=(k*delta).cos()-(j*delta).cos()
    re,im,coh,winner=summ(q.clamp_min(1e-75).log(),y)
    return dict(wrong_mass=float(wrong.sum(1).mean()),target_wrong=float((wrong*v).sum(-1).mean()),
        target_conditional=float((norm*v).sum(-1).mean()),confidence=float(corr.mean()),
        logit_aligned=float((re[:,k-1]-re[:,j-1]).mean()),winner=winner)
def forward_parts(m,x):
    e=m.E; h=m.heads; q=m.q(e[-1]).view(h,-1)
    k,v=m.kv(e).reshape(P+1,2,h,-1).unbind(1)
    s=(k*q).sum(-1)/(q.shape[-1]**.5); t=(s-s.amax(0)).exp(); tv=t[...,None]*v
    i,j=x.unbind(-1)
    heads=(tv[i]+tv[j]+tv[-1])/(t[i]+t[j]+t[-1])[...,None]
    w=m.o.weight.reshape(m.d,h,-1)
    parts=torch.einsum('nhf,dhf->nhd',heads,w)
    pre=parts.sum(1)+e[-1]
    post=m.b(F.relu(m.a(pre)))
    assert torch.allclose(m.u(pre+post),m(x),atol=1e-4,rtol=1e-5)
    return parts,pre,post
def circuit(m,x,k,deep):
    y=label(x,P);z=m(x).double(); a=fs(z); re,im,coh,winner=summ(z,y)
    b=B[k-1];out=a[:,k-1]@b.T
    j=7 if k==1 else 1; alt=a[:,j-1]@B[j-1].T
    angle=torch.atan2(im[:,k-1],re[:,k-1]); 
    baseline=accuracy(z,y); l=ce(z,y)
    fr=2*torch.pi/P
    rot=lambda v,f: ((v[:,None]-torch.arange(P)[None,:])*fr*f).cos()
    phasefixed=a[:,k-1].norm(dim=-1)[:,None]*(2/P)**.5*rot(y,k)
    q=z-out+(a[:,k-1]@b.T).roll(pow(k,-1,P),-1)
    qout=q.argmax(-1)
    result=dict(acc=baseline,CE=l,dominant=winner,
        target_power=float(coh[k-1]/coh.sum().clamp_min(1e-15)),
        target_re=float(re[:,k-1].mean()),target_amp=float(a[:,k-1].norm(dim=-1).mean()),
        target_phase=float(angle.abs().mean()/fr),
        target_only=accuracy(out,y),drop_target=accuracy(z-out,y),
        drop_competitor=accuracy(z-alt,y), phasefix=accuracy(z-out+phasefixed,y),
        overwrite_to_shift=float((qout==(y+pow(k,-1,P))%P).double().mean()),
        target_angular_neighbor_errors=int((((z.argmax(-1)-y)*k)%P).isin(torch.tensor([1,30])).sum()) if hasattr(torch.Tensor,'isin') else int(torch.isin(((z.argmax(-1)-y)*k)%P,torch.tensor([1,30])).sum()),
        errors=int((z.argmax(-1)!=y).sum()))
    shifts=[]; losses=[]; scores=[]
    for n in range(15):
        bn=B[n].to(m.E.dtype)
        e=torch.cat([m.E[:P]-bn@(bn.T@m.E[:P]),m.E[P:]])
        p=m(x,E=e)
        losses.append(ce(p,y)-l); scores.append(accuracy(p,y))
    result.update(input_CE=losses,input_acc=scores,top_input=int(np.argmax(losses))+1,
        target_input_power=float((B[k-1].T@m.E[:P].double()).square().sum()/((m.E[:P]-m.E[:P].mean(0)).square().sum()).clamp_min(1e-15)))
    if deep:
        parts,pre,post=forward_parts(m,x)
        def observe(q):
            r,ii,c,w=summ(q,y); return [accuracy(q,y),ce(q,y)-l,float(r[:,k-1].mean()),float(r[:,j-1].mean())]
        result.update(skip_only=observe(m.u(pre)),mlp_only=observe(m.u(post)),
            additive_re=[float(summ(m.u(t),y)[0][:,k-1].mean()) for t in (pre,post)],
            heads=[observe(m(x,mask_heads=(torch.arange(m.heads)!=h).float())) for h in range(m.heads)])
        # Within-model surgical restoration: leave all other frequencies intact; replace only the target output plane.
        for n,zz in [('restore_phase',z-out+phasefixed),('delete_output',z-out)]:
            result[n+'_CE']=ce(zz,y)-l
    return result

def run():
    global B
    torch.set_num_threads(2); B=torch.stack([basis(k,torch.zeros((),dtype=torch.float64)) for k in range(1,16)])
    c=read(ROOT/'manifest.json'); audit=read(ROOT/'audit.json')['hashes']; OUT.mkdir(exist_ok=True)
    rows=[]
    for root,sp in c['roots']:
        d=ROOT/str(root);tr,va,_=split(P,sp,c['frac']);ids=design(tr);yp=label(tr[ids],P)
        def examine(g,k,arm,f,pkt,stage):
            rel=f.relative_to(ROOT).as_posix()
            assert digest(f)==audit[rel],rel
            ck=load(f);m=model_from(ck,c['width'],'cpu'); z=ck['logits']
            out=(z[ids]/T).softmax(-1)
            rec=dict(root=root,g=g,k=k,arm=arm,stage=stage,path=rel,source=ck.get('meta',{}).get('source_sha'),
                in_packet=packet(pkt,yp,k) if pkt is not None else None,out_packet=packet(out,yp,k),
                train_correct=int((z.argmax(-1)==label(tr,P)).sum()),
                packet_correct=int((out.argmax(-1)==yp).sum()),dev=ck['dev'][str(k)],
                circuit=circuit(m,va,k,True))
            rows.append(rec)
        for k in MODES: examine(0,k,'founder',path(d,f'founder{k}',c['founder_steps']),None,'end')
        for g,k,arm,cg,row in roster(d,c,root,tr,ids):
            name,which,end,_,pkt,_,_=row
            examine(g,k,arm,path(d,name,end),pkt,'prefix' if which=='prefix' else 'end')
        print(root,len(rows),flush=True)
    assert len(rows)==790
    savejson(OUT/'mechanisms.json',dict(rows=rows))
if __name__=='__main__':
    with torch.no_grad(): run()

