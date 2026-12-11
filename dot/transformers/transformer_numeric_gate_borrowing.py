"""Borrowed ReLU gate assay, original validation only. No fitting."""
from collections import defaultdict
import json, math
import numpy as np
import torch
from transformer_numeric_causal_census import BASE,OUT,ArithmeticTransformer,split,sha,subset,forpart,phase,basis,acc,label

def pre(m,x,h=None):
    if h is None:h=forpart(m,x)[0]
    r=m.o(h.flatten(1))+m.E[-1]
    a=m.a(r)
    return r,a,a>0

def state(m,r,a,g):
    return m.u(r+m.b(a*g))

def matches(tr,x,p,seed,rep=8):
    yt=label(tr,p).tolist(); y=label(x,p).tolist()
    dt0=(tr[:,1]-tr[:,0])%p; dx0=(x[:,1]-x[:,0])%p
    dt=torch.minimum(dt0,p-dt0).tolist(); dx=torch.minimum(dx0,p-dx0).tolist()
    def group(v):
        d=defaultdict(list)
        for i,q in enumerate(v):d[q].append(i)
        return d
    sy=group(yt); sd=group(dt); psize=len(tr)
    assert all(yi in sy and di in sd for yi,di in zip(y,dx))
    rng=np.random.default_rng(seed)
    same_sum=[]; same_diff=[]; neither=[]
    for yy,dd in zip(y,dx):
        ss=[i for i in sy[yy] if dt[i]!=dd]
        ds=[i for i in sd[dd] if yt[i]!=yy]
        if not(ss and ds): raise ValueError("validation row lacks train support")
        a=rng.choice(ss,size=rep,replace=len(ss)<rep)
        b=rng.choice(ds,size=rep,replace=len(ds)<rep)
        null=[]
        while len(null)<rep:
            i=int(rng.integers(psize))
            if yt[i]!=yy and dt[i]!=dd:null.append(i)
        same_sum.append(a);same_diff.append(b);neither.append(null)
    return dict(same_sum=torch.tensor(np.asarray(same_sum)),same_difference=torch.tensor(np.asarray(same_diff)),neither=torch.tensor(neither))

def half(m,r,a,g,rt,yt,b):
    z=state(m,r,a,g.to(a.dtype)); pred=z.argmax(1)
    return float(pred.eq(yt).double().mean()),phase(z,yt,b)[0],float(pred.eq(rt).double().mean())

def assay(m,tr,x,donors,selected,rec):
    p=m.p;y=label(x,p); yt=label(tr,p)
    rr,aa,gg=pre(m,x); _s,_d,gt=pre(m,tr)
    z00=state(m,rr,aa,gg);assert torch.allclose(z00,m(x),atol=3e-4,rtol=5e-5)
    b=basis(selected,p,z00); bos=z00.argmax(1)
    out={'native_acc':acc(z00,y),'native_phase':phase(z00,y,b)[0],'positive_gate_fraction':float(gg.float().mean()),'native_matches':float((bos==y).float().mean())}
    for name,ids in donors.items():
        res=[]
        for i in range(ids.shape[1]):
            j=ids[:,i]; rd=gt[j]
            a1,p1,da=half(m,rr,aa,rd,yt[j],y,b)
            res.append([a1,p1,da,float((gg==rd).float().mean())])
        out[name]=np.mean(res,axis=0).tolist()
    for mode,tag in [(selected,'selected'),(rec['target'],'intended')]:
        b=basis(mode,p,z00)
        base=phase(z00,y,b)[0]
        res=[]
        for s in [-1,1]:
            shift=s*pow(mode,-1,p); lab=(y+shift)%p
            h,_=forpart(m,x,1,1,mode,s)
            r1,a1,g1=pre(m,x,h)
            z11=state(m,r1,a1,g1)
            z10=state(m,r1,a1,gg)
            z01=state(m,rr,aa,g1)
            dd=[z10-z00,z01-z00,z11-z10-z01+z00]
            assert torch.allclose(sum(dd),z11-z00,atol=3e-4,rtol=5e-5)
            def pred(z):return z.argmax(1)
            res.append(dict(accuracy=[acc(z,lab) for z in [z11,z10,z01,z00]],
                            relative=[float(pred(z).eq((bos+shift)%p).double().mean()) for z in [z11,z10,z01,z00]],
                            target_phase_change=[phase(z,lab,b)[0] for z in dd],
                            native_phase_change=[phase(z,y,b)[0] for z in dd],
                            gate_flips=float((g1!=gg).float().mean())))
        out['phase_'+tag]=res
    return out

def want(r):
    fam=r['family']; g=r['generation']
    return ((fam=='p31_packet_g10' and g in [0,1,2,5,10]) or
            (fam=='e1_scale_p61_confirm' and g in [0,10]) or
            (fam in ['e1_scale_p127_dev_half_indep','e1_scale_p127_dev_split_wd'] and g in [0,1]) or
            (r['arm']=='arithmetic' and r['p']<=251 and g in [1500,3000,6000,12000]))

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rows=[json.loads(x) for x in (OUT/'numeric_full.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[r for r in rows if want(r)]
    memo={}
    with (OUT/'numeric_gate_borrowing.jsonl').open('w',encoding='utf-8') as dest:
        for i,r in enumerate(rows):
            p=r['p']; s=r['split']; f=r['fraction'];key=(p,s,f)
            path=BASE/r['path']; assert sha(path)==r['sha256']
            ck=torch.load(path,map_location='cpu',weights_only=True)
            m=ArithmeticTransformer(p,ck['model']['E'].shape[1],4,'relu').eval();m.load_state_dict(ck['model'])
            if key not in memo:
                tr,va,_=split(p,s,f);va=subset(va,s+12021,1024)
                # Match donors on the complete training split, evaluate exactly the original validation rows/sample.
                memo[key]=(tr,va,matches(tr,va,p,s+55593))
            tr,va,donors=memo[key]
            vals=assay(m,tr,va,donors,r['dominant'],r)
            assert abs(vals['native_acc']-r['accuracy']['full'])<1e-10
            dest.write(json.dumps({k:r[k] for k in ['family','p','root','mode','generation','arm','path','sha256','dominant','target','n']}|vals,allow_nan=False)+'\n'); dest.flush()
            if (i+1)%25==0:print(i+1,len(rows),flush=True)
    print('gate-borrowing',len(rows))
if __name__=='__main__':main()

