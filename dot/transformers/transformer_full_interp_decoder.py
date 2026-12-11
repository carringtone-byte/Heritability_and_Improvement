"""Exploratory post-audit decoder interventions. Reads only original validation pairs."""
import hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformer_p31_sentence_decoder import BASE, FRESH, G, ARMS, TRAIN, NEW, Decoder, P, VID, basis, split, tokenize

OUT=Path(__file__).resolve().parent/'transformer_runs'/'transformer_full_interp'/'decoder'
S=(1,3,8)
CIRCS=('r','r+relu','r+sq','r+both','r+bilin','r+relu+bilin','r+sq_nonbilin','r+relu+sq_nonbilin','bilin','bias+bilin','r+sq_crossonly','r+sq_selfonly')
def folder_iter():
    for root,sp in FRESH:
        for k in G:
            yield root,sp,k,0,'founder',BASE/str(root)/f'G00_k{k}.pt'
            for a in ARMS:
                for g in range(1,11):
                    yield root,sp,k,g,a,BASE/str(root)/f'G{g:02}_k{k}_{a}.pt'

def val_input(va,t):
    seq=[]; operands=[]
    for x,y in va.tolist():
        for a,b in ([(x,y),(y,x)] if x!=y else [(x,y)]):
            seq.append(tokenize((a,b),t));operands.append((a,b))
    a,b=torch.tensor(operands).T
    pa=t.split().index('a')+1;pb=t.split().index('b')+1
    return torch.tensor(seq),a,b,pa,pb

def get_qkv(m,e):
    return m.qkv(e).view(len(e),e.shape[1],3,m.h,m.w//m.h).permute(2,0,3,1,4)
def routes(q,k): return (q[:,:,-1:,:]@k.transpose(-2,-1)/math.sqrt(k.shape[-1])).softmax(-1)
def mapped(m,h,mask=15):
    use=torch.tensor([(mask>>j)&1 for j in range(m.h)],dtype=h.dtype)
    return m.o((h*use[None,:,None]).flatten(1))
def tail(m,r):
    u,v=m.a(r).chunk(2,-1)
    return m.out(r+m.b(torch.cat((u.relu(),v.square()),-1)))

def decomp(m,e,w,v,pa,pb):
    n,L=e.shape[:2]
    # Exact decomposition of the square branch with native attention fixed.
    def contribution(keys):
        return mapped(m,(w[...,keys]@v[:,:,keys,:]).squeeze(-2))
    ha=contribution([pa]);hb=contribution([pb])
    c=e[:,-1]+contribution([j for j in range(L) if j not in (pa,pb)])
    r=c+ha+hb
    u,t=m.a(r).chunk(2,-1)
    ct,at,bt=(m.a(x).chunk(2,-1)[1] for x in (c,ha,hb))
    expand=lambda z: m.b(torch.cat((torch.zeros_like(u),z),-1))
    rel=m.b(torch.cat((u.relu(),torch.zeros_like(t)),-1))
    sq=expand(t.square());bil=expand(2*at*bt)
    cross=expand(2*(ct*at+ct*bt+at*bt));selfonly=expand(ct.square()+at.square()+bt.square())
    assert torch.allclose(sq,cross+selfonly,atol=.0002,rtol=.0001)
    return {'r':r,'r+relu':r+rel,'r+sq':r+sq,'r+both':r+rel+sq,'r+bilin':r+bil,
        'r+relu+bilin':r+rel+bil,'r+sq_nonbilin':r+sq-bil,'r+relu+sq_nonbilin':r+rel+sq-bil,
        'bilin':bil,'bias+bilin':bil,'r+sq_crossonly':r+cross,'r+sq_selfonly':r+selfonly}

def metric(z,y,basepred=None):
    p=z.argmax(-1)
    n=len(y); yy=y+2
    q=z[:,2:P+2]; targ=q.gather(1,y[:,None]).squeeze(-1)
    outr=z.clone();outr[torch.arange(n),yy]=-torch.inf
    out=dict(n=n,acc=float((p==yy).float().mean()),margin=float((targ-outr.max(-1).values).mean()),
       valid=float(((p>=2)&(p<P+2)).float().mean()))
    if basepred is not None:
        sel=basepred==yy
        out['native_same']=float((p==basepred).float().mean())
        out['native_correct_n']=int(sel.sum())
    return out

def shifted_metric(z,y,orig,bz,s):
    out=metric(z,y)
    sel=bz.argmax(-1)==orig+2
    out['correct_native']=float((z.argmax(-1)[sel]==y[sel]+2).float().mean()) if sel.any() else None
    out['equiv_rmse']=float(((z[:,2:2+P]-bz[:,2:2+P].roll(s,-1))**2).mean().sqrt())
    return out

def energies(z,k,a,b):
    # Regress Fourier component of answer logits on cos/sin of sum and difference.
    # On sampled validation pairs these predictors need not be orthogonal.
    y=z[:,2:P+2]@basis(k,z)
    wa=2*math.pi*k*a/P; wb=2*math.pi*k*b/P
    def f(x):return [x.cos(),x.sin()]
    X=torch.stack([torch.ones_like(wa),*f(wa),*f(wb),*f(wa+wb),*f(wa-wb)],-1)
    fit=lambda x: x@torch.linalg.lstsq(x,y).solution
    ss=(y-y.mean(0)).square().sum()
    err=(fit(X)-y).square().sum();es=(fit(X[:,[0,1,2,3,4,7,8]])-y).square().sum()
    ed=(fit(X[:,:7])-y).square().sum()
    return dict(sum_partial=float((es-err)/ss.clamp_min(1e-9)),diff_partial=float((ed-err)/ss.clamp_min(1e-9)),
        r2=float(1-err/ss.clamp_min(1e-9)),target_rms=float(y.square().mean().sqrt()))

def audit_conditions(m,k,alt,x,a,b,pa,pb,extended):
    out=[]
    e=m.emb(x);q,keys,v=get_qkv(m,e);w=routes(q,keys)
    ev=lambda w,v:tail(m,e[:,-1]+mapped(m,(w@v).squeeze(-2)))
    base=m(x);pred=base.argmax(-1); y=(a+b)%P
    assert torch.allclose(ev(w,v),base,atol=.001,rtol=.00015)
    def record(family,condition,z,label=y,shift=None,**extra):
        d=metric(z,label,pred) if shift is None else shifted_metric(z,label,y,base,shift)
        out.append(dict(family=family,condition=condition,**d,**extra))
    record('baseline','native',base)
    en=m.emb.weight[2:2+P]
    target=basis(k,en); proj=target@(target.T@en);altb=basis(alt,en); ap=altb@(altb.T@en)
    def rotated(sa,sb,projection,full=False):
        ep=e.clone()
        for off,i,j in [(sa,pa,a),(sb,pb,b)]:
            ep[:,i]=en[(j+off)%P] if full else e[:,i]+projection[(j+off)%P]-projection[j]
        return ep
    trace_shifts=S if extended else S[:1]
    for bin in trace_shifts:
        s=(bin*pow(k,-1,P))%P
        for name,sa,sb in [('A',s,0),('B',0,s),('cancel',s,-s),('double',s,s),('opposite',-s,s),('unequal',s,-2*s)]:
            eq=rotated(sa,sb,proj);qq,kk,vv=get_qkv(m,eq);ww=routes(qq,kk)
            sy=(sa+sb)%P; ll=(y+sy)%P
            record('phase',f'{name}/{bin}',ev(ww,vv),ll,sy)
            # A true integer-token substitution can leave the validation set; score it only
            # where the substituted ordered pair remains in the original validation split.
            if extended:
                va_map=torch.zeros((P,P),dtype=torch.bool);va_map[a,b]=True
                ok=va_map[(a+sa)%P,(b+sb)%P]
                if ok.any():
                    z=ev(ww,vv);zp=m(torch.cat((x[:,:pa],(((a+sa)%P)+2)[:,None],x[:,pa+1:pb],(((b+sb)%P)+2)[:,None],x[:,pb+1:]),-1))
                    out.append(dict(family='lexical_positive',condition=f'{name}/{bin}',n=int(ok.sum()),acc=float((zp[ok].argmax(-1)==ll[ok]+2).float().mean()),agree=float((zp[ok].argmax(-1)==z[ok].argmax(-1)).float().mean())))
                if bin==1 and name in ('A','B','cancel','double'):
                    record('routes',f'{name}/values_only',ev(w,vv),ll,sy)
                    record('routes',f'{name}/keys_only',ev(ww,v),ll,sy)
                    record('routes',f'{name}/neither',base,ll,sy)
        if extended:
            s_alt=(bin*pow(alt,-1,P))%P
            zz=rotated(s_alt,s_alt,ap); uq,uk,uv=get_qkv(m,zz)
            record('control',f'rival/{bin}',ev(routes(uq,uk),uv))
    dc=decomp(m,e,w,v,pa,pb)
    assert torch.allclose(m.out(dc['r+both']),base,atol=.001,rtol=.00015)
    for name,d in dc.items():
        zz=m.out(d)
        if name=='bilin':zz=zz-m.out.bias
        record('branches',name,zz,**energies(zz,k,a,b))
    if extended:
        L=x.shape[1]
        hard={ 'flat_all':torch.ones_like(w)/L, 'mean_same_template':w.mean(0,keepdim=True).expand_as(w) }
        for nm,ix in [('flat_operands',[pa,pb]),('A_only',[pa]),('B_only',[pb]),('non_operands',[j for j in range(L) if j not in [pa,pb]])]:
            ww=torch.zeros_like(w);ww[...,ix]=1/len(ix);hard[nm]=ww
        for nm,ww in hard.items():record('overwrite_attention',nm,ev(ww,v))
        raw=(w@v).squeeze(-2)
        for mask in range(16):
            record('headmask',str(mask),tail(m,e[:,-1]+mapped(m,raw,mask)))
        for j in range(m.h):
            out.append(dict(family='attention_mass',condition=str(j),n=len(x),acc=float(w[:,j,:, [pa,pb]].sum(-1).mean())))
    return out

@torch.inference_mode()
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True,parents=True)
    audit=json.loads((BASE/'audit.json').read_text());f=OUT/('smoke.jsonl' if args.smoke else 'decoder_audit.jsonl')
    if f.exists(): raise FileExistsError(f)
    start=time.monotonic(); todo=list(folder_iter())
    if args.smoke:todo=[todo[0],todo[10],todo[-1]]
    with f.open('x',encoding='utf-8') as h:
        for root,sp,k,g,arm,ckpath in todo:
            rel=ckpath.relative_to(BASE).as_posix()
            assert hashlib.sha256(ckpath.read_bytes()).hexdigest()==audit['hashes'][rel],rel
            ck=torch.load(ckpath,map_location='cpu',weights_only=True)
            m=Decoder(64);m.load_state_dict(ck['model']);m.eval()
            _,va,_=split(P,sp,.85)
            extended=g in (0,1,5,10)
            for t in (*TRAIN,*NEW):
                if not extended and t not in (TRAIN[0],NEW[0]):continue
                x,a,b,pa,pb=val_input(va,t)
                rows=audit_conditions(m,k,ck['alt'],x,a,b,pa,pb,extended)
                for row in rows:
                    h.write(json.dumps(dict(root=root,k=k,g=g,arm=arm,wording='new' if t in NEW else 'seen',template=t,**row),allow_nan=False)+'\n')
            h.flush()
            if g==10:print(root,k,arm,round(time.monotonic()-start,1),flush=True)
    print(f,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()

