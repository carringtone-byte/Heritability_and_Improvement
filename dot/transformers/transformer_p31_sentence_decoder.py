"""A small causal next-word LM for mod-31 English, with fresh-weight lineages."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from transformer_e1 import savejson, savept, basis
from transformer_calibration import split,label
P=31
D=Path(__file__).resolve().parent
BASE=D/'transformer_runs'/'p31_sentence_decoder_v4'
NUM=('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty '+ ' '.join('twenty-'+x for x in 'one two three four five six seven eight nine'.split())+' thirty').split()
TRAIN=('a plus b equals','the sum of a and b equals','a plus b is equal to')
NEW=('the sum of a plus b equals','a and b is equal to')
TOK=['<pad>','<bos>']+NUM+sorted(set(' '.join(TRAIN+NEW).split())-{'a','b'})
VID={w:i for i,w in enumerate(TOK)}
G=(1,7)
FRESH=((1030011,1040077),(1030023,1040089),(1030041,1040103),(1030063,1040117),(1030099,1040137))
DEV=((1020007,1020083),(1020029,1020097))
ARMS=('transport','guided','codec','shuffled')
CFG=dict(steps=3300,width=64,anchor=62,lr=.003,wd=.4,weight=1.,seeds=FRESH,gens=10,arms=ARMS,version=4)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def tokenize(row,tmp):
    return [VID['<bos>']]+[VID[NUM[int(row[0])]] if t=='a' else VID[NUM[int(row[1])]] if t=='b' else VID[t] for t in tmp.split()]
def prompts(pairs,templates,flip=True):
    vals=[]; ys=[]
    for temp in templates:
        for a,b in pairs.tolist():
            vals.append(tokenize((a,b),temp));ys.append((a+b)%P)
            if flip and a!=b:vals.append(tokenize((b,a),temp));ys.append((a+b)%P)
    n=max(map(len,vals))
    return torch.tensor([z+[0]*(n-len(z)) for z in vals]), torch.tensor(ys)
class Decoder(nn.Module):
    """Standard single masked self-attention block; optimized last-position pass."""
    def __init__(self,w):
        super().__init__();self.w=w;self.h=4
        self.emb=nn.Embedding(len(TOK),w)
        self.pos=nn.Embedding(12,w)
        self.qkv=nn.Linear(w,3*w,bias=False);self.o=nn.Linear(w,w,bias=False)
        self.a=nn.Linear(w,w*3,bias=False);self.b=nn.Linear(w*3,w,bias=False)
        self.out=nn.Linear(w,len(TOK))
        with torch.no_grad():self.emb.weight.mul_(.20);self.pos.weight.mul_(.12)
    def latent(self,x,E=None,last=True):
        e=(self.emb(x) if E is None else F.embedding(x,E))+0
        q,k,v=self.qkv(e).view(len(x),x.shape[1],3,self.h,self.w//self.h).permute(2,0,3,1,4)
        if last:
            idx=((x!=0).sum(1)-1)
            q=q[torch.arange(len(x),device=x.device),:,idx,:].unsqueeze(2)
            e=e[torch.arange(len(x),device=x.device),idx,:]
            z=F.scaled_dot_product_attention(q,k,v,(x!=0)[:,None,None,:]).transpose(1,2).reshape(len(x),self.w)
        else:
            z=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(len(x),x.shape[1],self.w)
        r=e+self.o(z)
        u=self.a(r); a,c=u.chunk(2,dim=-1)
        return r+self.b(torch.cat([F.relu(a),c.square()],dim=-1))
    def forward(self,x,E=None,last=True):return self.out(self.latent(x,E,last))
def center(z):return z-z.mean(-1,keepdim=True)
def polar(y,z):
    u=torch.arange(P,device=z.device,dtype=z.dtype)
    return 2*math.pi/P*(u[None,:]-y[:,None])
def strengths(z,y):
    v=polar(y,z)
    return torch.stack([torch.stack([(z*(v*j).cos()).mean(),(z*(v*j).sin()).mean()]).norm() for j in range(1,16)])
def packetids(tr,count):
    out=[]
    groups=[torch.where(label(tr,P)==i)[0].tolist() for i in range(P)]
    assert all(groups)
    for u in range(count//P):
        for g in groups:out.append(g[u%len(g)])
    return tr[out]
def wmask(y):return ~F.one_hot(y,P).bool()
def renorm(z,y):
    mask=wmask(y)
    w=z[mask].reshape(-1,P-1)
    w=center(w)
    return w/w.square().mean(-1,keepdim=True).sqrt().clamp_min(.05)
def psource(z,y,arm,seed):
    # Spectral codec reads the teacher's phase-locked mode from its own packet.
    # No founder mode label supplied, no re-fitting on held-out, no old teacher.
    if arm=='raw':return renorm(z,y),None
    k=int(strengths(z,y).argmax())+1
    b=basis(k,z);part=(z@b)@b.T
    if arm=='transport':
        keys=(torch.arange(P)[None,:]+y[:,None])%P
        canon=center(part.gather(1,keys).mean(0,keepdim=True))[0]
        return (canon/canon.square().mean().sqrt().clamp_min(1e-5)*math.sqrt(.5)*5),k
    w=renorm(part,y)
    if arm=='shuffled':
        g=torch.Generator().manual_seed(seed)
        perm=torch.rand(w.shape,generator=g).argsort(-1).to(w.device)
        w=w.gather(1,perm)
    return w,k

@torch.inference_mode()
def score(m,x,y,k,alt=None):
    z=m(x);u=z[:,2:2+P]; pred=z.argmax(-1)
    def fit(v):return float((v.argmax(-1)==y).float().mean())
    def ap(e):return m(x,E=e)
    b=basis(k,u);part=(u@b)@b.T
    spec=strengths(u,y).square()
    alt=alt or (int(spec.clone().index_fill_(0,torch.tensor([k-1],device=x.device),-1).argmax())+1)
    bb=basis(alt,u);notpart=(u@bb)@bb.T
    def eproj(j):
        bn=basis(j,u);return bn@(bn.T@m.emb.weight[2:2+P])
    def emb_change(n):return torch.cat([m.emb.weight[:2],n,m.emb.weight[2+P:]])
    e=m.emb.weight[2:2+P];pe=eproj(k);ae=eproj(alt);h=pow(k,-1,P)
    def allpred(qq):return torch.cat([z[:,:2],qq,z[:,2+P:]],-1).argmax(-1)
    shift=lambda qq,diff:float((allpred(qq)==(y+diff)%P+2).float().mean())
    native_correct=pred==y+2
    held=float(spec[k-1]/spec.sum().clamp_min(1e-12))
    # Native answer-logit interventions; no margin amplification or phase oracle.
    neg=u-part+part.roll(-h,-1); pos=u-part+part.roll(h,-1)
    # Upstream intervention rotates the lexical phase of both operands at once.
    # A one-bin rotation of each operand should change the answer by two bins.
    up=ap(emb_change(e-pe+pe.roll(-h,0)))[:,2:2+P]
    alt_h=pow(alt,-1,P)
    other=ap(emb_change(e-ae+ae.roll(-alt_h,0)))[:,2:2+P]
    abl=ap(emb_change(e-pe))[:,2:2+P]
    full=ap(emb_change(e.roll(-h,0)))[:,2:2+P]
    def stable(qq):return float((allpred(qq)==pred).float().mean())
    return dict(n=len(y),correct=int(native_correct.sum()),acc=float(native_correct.float().mean()), valid=float(((pred>=2)&(pred<2+P)).float().mean()),
             share=held,dominant=int(spec.argmax())+1,alt=alt,
             only=fit(part),delete=fit(u-part),shift=(shift(pos,h)+shift(neg,-h))/2,
             alt_stable=(stable(u-notpart+notpart.roll(alt_h,-1))+stable(u-notpart+notpart.roll(-alt_h,-1)))/2,
             lex_delete=float((allpred(abl)==y+2).float().mean()),lex_shift=shift(up,2*h),lex_alt_stable=stable(other),lex_oracle=shift(full,2*h),
             canonical_acc=fit(u))
def metrics(m,x,y,k,alt=None):
    q=score(m,x,y,k,alt)
    # Causal readout certificate, distinct from stricter upstream preference certificate.
    q['pass']=bool(q['acc']>=.9 and q['dominant']==k and q['only']>=.9 and q['delete']<=.2 and q['shift']>=.9 and q['alt_stable']>=.9)
    q['strong']=bool(q['pass'] and q['lex_shift']>=.8 and q['lex_delete']<=.3 and q['lex_alt_stable']>=.8)
    return q
def devsets(x):return {j:prompts(x,t) for j,t in [('seen',TRAIN),('new',NEW)]}
def tension(z,y,pkt):
    wrong=z[wmask(y)].view(-1,P-1)
    return F.mse_loss(center(wrong)/12,pkt)
def mk(c,seed):
    torch.manual_seed(seed);return Decoder(c['width']).to(c['device'])
def fit(c,f,seed,k,X,Y,AX,AY,vd,target=None,founder=False,guide=None):
    time0=time.monotonic()
    m=mk(c,seed)
    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['wd'],fused=X.is_cuda)
    device=X.device;n=len(X)
    gen=torch.Generator(device=device).manual_seed(seed+127105)
    hist=[]
    B=basis(guide,m.emb.weight) if guide is not None else None
    def project():
        if B is not None:
            with torch.no_grad(): m.emb.weight[2:2+P].copy_(B@(B.T@m.emb.weight[2:2+P]))
    project()
    for t in range(1,c['steps']+1):
        ix=torch.randint(n,(192,),device=device,generator=gen)
        # Fixed support is always available, stochastic minibatches make recipe cheap.
        aidx=torch.randint(len(AX),(90,),device=device,generator=gen)
        opt.zero_grad(set_to_none=True)
        if founder or (target is not None and target.ndim==1):
            z=m(X[ix]); ab=polar(Y[ix],z)
            tv=(ab*k).cos()*5 if founder else target[(torch.arange(P,device=device)[None,:]-Y[ix,None])%P]
            loss=.05*F.cross_entropy(z,Y[ix]+2)+F.mse_loss(center(z[:,2:2+P]),tv)
        else:
            xx=torch.cat((X[ix],AX[aidx]));z=m(xx)
            loss=F.cross_entropy(z[:len(ix)],Y[ix]+2)
            if target is not None:
                loss+=c['weight']*tension(z[len(ix):,2:2+P],AY[aidx],target[aidx])
        loss.backward();opt.step();project()
        if t in (c['steps']//2,c['steps']):
            with torch.no_grad():
                ranked=strengths(m(AX)[:,2:2+P],AY);ranked[k-1]=-1.;alt=int(ranked.argmax())+1
            value={s:metrics(m,x.to(device),y.to(device),k,alt) for s,(x,y) in vd.items()}
            hist.append((t,value))
    with torch.no_grad(): sender=m(AX)[:,2:2+P].cpu()
    return dict(model=m.cpu().state_dict(),sender=sender,history=hist,seconds=time.monotonic()-time0,
        steps=c['steps'],alt=alt,guide=guide,seed=seed,target=None if target is None else target.cpu(),k=k)
def batch(c,path,root,sp,k,g,arm,source,tr,va, AX,AY,X,Y):
    seed=root+149273*g
    source_sha=sha(source) if source else None
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert (ck['seed'],ck['k'],ck['source_sha'])==(seed,k,source_sha)
        return
    pkt=mode=None
    if source is not None:
        sc=torch.load(source,map_location='cpu',weights_only=True)
        pkt,mode=psource(sc['sender'],AY.cpu(),arm,seed+271)
        pkt=pkt.to(c['device'])
    o=fit(c,path,seed,k,X,Y,AX,AY,devsets(va),pkt,g==0,k if g==0 else mode if arm in ('transport','guided') else None)
    o.update(g=g,source_sha=source_sha,source_mode=mode,arm=arm)
    savept(path,o)
    d=o['history'][-1][1];print(root,k,g,arm,mode,round(o['seconds'],1),[(q,round(v['acc'],3),round(v['shift'],3),round(v['lex_shift'],3),v['pass'],v['strong']) for q,v in d.items()],flush=True)
def run(c,base,stage):
    base.mkdir(exist_ok=True,parents=True);m=base/'manifest.json'
    manifest=dict(cfg=c,words=NUM,tokens=TOK,train_templates=TRAIN,unseen_templates=NEW)
    if m.exists():assert read(m)==json.loads(json.dumps(manifest))
    else:
        assert stage=='train'
        savejson(m,manifest)
    aud={}; test_rows=[];co=0
    if stage=='score':old=read(base/'audit.json')['hashes'];assert not (base/'heldout.json').exists()
    for root,sp in c['seeds']:
        tr,va,te=split(P,sp,.85)
        folder=base/str(root);folder.mkdir(exist_ok=True)
        X,Y=[x.to(c['device']) for x in prompts(tr,TRAIN)]
        ax,ay=prompts(packetids(tr,c['anchor']),TRAIN,False); AX,AY=ax.to(c['device']),ay.to(c['device'])
        def do(k,g,arm,source,f):
            nonlocal co
            if stage=='train':
                batch(c,f,root,sp,k,g,arm,source,tr,va,AX,AY,X,Y);return
            rel=f.relative_to(base).as_posix();aud[rel]=sha(f)
            if stage=='score':assert old[rel]==aud[rel]
            ck=torch.load(f,map_location='cpu',weights_only=True)
            assert ck['source_sha']==(sha(source) if source else None)
            if source:
                st=torch.load(source,map_location='cpu',weights_only=True)
                pkt,mode=psource(st['sender'],ay,arm,ck['seed']+271)
                assert torch.equal(ck['target'],pkt) and ck['source_mode']==mode
            else: assert ck['target'] is None
            model=Decoder(c['width']);model.load_state_dict(ck['model']);model.eval()
            with torch.no_grad():assert torch.allclose(model(ax)[:,2:2+P],ck['sender'],rtol=1e-4,atol=.001),rel
            if stage=='score':
                r=dict(root=root,k=k,g=g,arm=arm,source_mode=ck['source_mode'])
                for j,(x,y) in devsets(te).items():r[j]=metrics(model,x,y,k,ck['alt'])
                test_rows.append(r)
        for k in G:
            f0=folder/f'G00_k{k}.pt';do(k,0,'founder',None,f0)
            for a in c['arms']:
                p=f0
                for g in range(1,c['gens']+1):
                    f=folder/f'G{g:02}_k{k}_{a}.pt';do(k,g,a,p,f);p=f
        print(root,stage,'complete',flush=True)
    if stage=='audit':
        assert not (base/'heldout.json').exists()
        savejson(base/'audit.json',dict(hashes=aud,manifest_sha=sha(m)))
    if stage=='score':
        assert old==aud and read(base/'audit.json')['manifest_sha']==sha(m)
        savejson(base/'heldout.json',dict(rows=test_rows,audit_sha=sha(base/'audit.json')))
def read(x):return json.loads(x.read_bytes())
def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','audit','score']);p.add_argument('--pilot',action='store_true');p.add_argument('--smoke',action='store_true')
    a=p.parse_args(); c=dict(CFG,device='cuda' if torch.cuda.is_available() else 'cpu');base=BASE
    if a.smoke:
        c.update(seeds=DEV[:1],gens=2,steps=4,device='cpu');base=BASE.with_name(BASE.name+'_smoke')
    elif a.pilot:
        c.update(seeds=DEV[:1],gens=2,arms=('transport',));base=BASE.with_name(BASE.name+'_pilot')
    run(c,base,a.stage)
if __name__=='__main__':main()

