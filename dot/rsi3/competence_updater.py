"""Competence-controlled bounded neural updater assay. See REVERSAL_PROTOCOL.md."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
from controller import soft
from itertools import product
D=Path(__file__).resolve().parent
MODS=(31,61,127,251,499,997)
GEN=10
Q=8
W=(0.,.25,1.)
SEEDS=tuple(81091+541*j for j in range(16))
ARMS=('recursive','fixed_meta','first_order','shuffled_meta')
SH=(4,48)
PHD=11
REF=np.array([.5,.5,0.,-.7,0.,-.35,-.5,-.8,-1.2,0.,0.])
# Level >0 counts factor interactions. Row 0 is shared, row >0 contextual.
levels=[]
cols=[]
for ids in product(range(4),range(3),range(2),range(2)):
    a=np.ones((1,))
    for n,i in zip((4,3,2,2),ids):
        h=np.cos(np.pi*(np.arange(n)+.5)*i/n)*np.sqrt((1 if i==0 else 2)/n)
        a=np.kron(a,h)
    cols.append(a);levels.append(sum(i>0 for i in ids))
BASIS=np.stack(cols,axis=1)
assert np.allclose(BASIS.T@BASIS,np.eye(48))
GROUP=np.stack([np.array(levels)+5*(i>0) for i in range(4)])
# Same update map also operates on its own 11 parameters. Its first ten
# coordinates are grouped as shared/contextual effects; last is damping/radius.
META_GROUP=np.array([j for j in range(10)]+[0])

def save(f,data):
    f.parent.mkdir(parents=True,exist_ok=True)
    t=f.with_suffix('.tmp')
    t.write_text(json.dumps(data,allow_nan=False,indent=1),encoding='utf8');t.replace(f)

def bank(p,part):
    f=D/'bank'/'competence'/f'{part}_{p}.json'
    raw=f.read_bytes();b=json.loads(raw)
    r=b['rows'];assert b['p']==p and b['part']==part and len(r)==12
    x=np.array([k['context'] for k in r])
    y=np.stack([np.concatenate([np.c_[h['score'],np.full(12,h['step']/k['steps'])] for h in k['history']]) for k in r])
    assert y.shape==(12,48,5) and np.isfinite(y).all()
    return x,y,hashlib.sha256(raw).hexdigest()

def reward(y,p,w):
    a,ce,mode,packet,time=np.moveaxis(y,-1,0)
    return a-.12*ce/np.log(p)+w*.22*np.tanh(mode/.3)-.14*time

def score(t,x,r):
    logits=np.einsum('nd,...dk->...nk',x,t@BASIS.T)
    return np.mean(np.sum(soft(logits)*r,axis=-1),axis=-1)

def outcomes(t,x,y):
    pi=soft(np.einsum('nd,...dk->...nk',x,t@BASIS.T))
    mu=np.mean(np.sum(pi[...,None]*y,axis=-2),axis=-2)
    ok=(y[...,0]>=.8)&(y[...,2]>=.05)&(y[...,3]>0.)
    success=np.mean(np.sum(pi*ok,axis=-1),axis=-1)
    cost=np.mean(np.sum(pi*(ok*y[...,4]+~ok),axis=-1),axis=-1)
    return np.concatenate([mu,success[...,None],cost[...,None]],axis=-1)

def update(phi,d,v,group,radius,ridge=True):
    # Fit local directional derivatives under a learned structured Gaussian
    # prior. This exact same map is applied to theta and to phi.
    v=v.reshape((len(v),-1));group=np.asarray(group)
    if ridge:
        h=np.exp(np.clip(phi[...,group.ravel()],-3,3))*(group.ravel()%5!=0 if group.ndim==2 else 1)
        k=(v*h[...,None,:])@v.T
        eye=np.eye(len(v))
        a=np.linalg.solve(k+(.22*np.trace(k,axis1=-2,axis2=-1)[...,None,None]/len(v)+1e-9)*eye,
                          np.broadcast_to(d,np.shape(k)[:-1])[...,None])[...,0]
        grad=(a@v)*h
    else:
        grad=d@v
        grad=np.broadcast_to(grad,np.shape(phi)[:-1]+np.shape(grad))
    scale=radius*(.45+1.1/(1+np.exp(-phi[...,10])))
    n=np.linalg.norm(grad,axis=-1)
    return (grad*(scale/np.maximum(n,1e-12))[...,None]).reshape(np.shape(phi)[:-1]+group.shape)

def draw(rng,shape,q=Q):
    z=rng.normal(size=(q,)+shape)
    if shape==SH:z[:,:,GROUP[0]==0]=0
    return z

def stock(rng,j):
    t=rng.normal(0,.20,SH)
    t[:,GROUP[0]==0]=0
    # Include a moderately concentrated regime, without oracle information.
    if j%2:t[0]*=4
    return t

def ndirs(t,x,r,e,eps=.20):
    return (score(t+eps*e,x,r)-score(t-eps*e,x,r))/(2*eps)

def evolve(p,w,seed,part,version):
    x,y,_=part;r=reward(y,p,w)
    rng=np.random.default_rng(157949+31*p+seed)
    p0=REF+rng.normal(0,.055,PHD)
    t0=stock(rng,0)
    state={a:(t0.copy(),p0.copy()) for a in ARMS}
    hist={a:[] for a in ARMS}
    for g in range(GEN+1):
        for a,(t,f) in state.items():hist[a].append((t.copy(),f.copy()))
        if g==GEN:break
        A,B=rng.permutation(12).reshape(2,6)
        e=draw(rng,SH);ep=draw(rng,(PHD,))
        perm=rng.permutation(Q)
        packets=[]
        for j in range(6):
            o=stock(rng,j+g);e2=draw(rng,SH)
            packets.append((o,e2,ndirs(o,x[A],r[A],e2)))
        for a,(t,f) in state.items():
            d=ndirs(t,x[A],r[A],e)
            tt=t+update(f,d,e,GROUP,4.)
            vals=[]
            candidates=np.concatenate([f+.3*ep,f-.3*ep])
            for o,e2,d2 in packets:
                vals.append(score(o+update(candidates,d2,e2,GROUP,4.),x[B],r[B]))
            v=np.mean(vals,axis=0);dv=(v[:Q]-v[Q:])/.6
            if a=='shuffled_meta':dv=dv[perm]
            if a!='first_order':
                anchor=f if a!='fixed_meta' else REF
                f=np.clip(f+update(anchor,dv,ep,META_GROUP,1.0,ridge=a!='fixed_meta' or version=='ridge'),-2.8,2.8)
            state[a]=(tt,f)
    return hist

def evaluate(p,w,s,h,adapt,test,transfer=None):
    xa,ya,_=adapt;xt,yt,_=test
    ra,rt=reward(ya,p,w),reward(yt,p,w)
    rng=np.random.default_rng(197531+s+43*p)
    rows=[]
    # Fresh common stock policies and paired readout for every compared updater.
    us=[]
    for j in range(24):
        t=stock(rng,j);e=draw(rng,SH,32);idx=rng.permutation(len(xa))[:6]
        us.append((t,e,ndirs(t,xa[idx],ra[idx],e),score(t,xt,rt),outcomes(t,xt,yt)))
    states=[(a,g,t,f) for a in ARMS for g,(t,f) in enumerate(h[a])]
    gt,g0=h['recursive'][0]
    tt,g10=h['recursive'][-1]
    onlystep=g0.copy();onlystep[-1]=g10[-1]
    onlyprior=g10.copy();onlyprior[-1]=g0[-1]
    sat=g0.copy();sat[-1]=2.8
    states.extend([('step_only',10,tt,onlystep),('prior_only',10,tt,onlyprior),('fixed_max_step',10,gt,sat)])
    if transfer is not None:states.extend([('transfer_31',10,h['recursive'][0][0],transfer)])
    packed=np.stack([u[3] for u in states])
    for q in (2,4,8,16,32):
        gs=[];raw=[]
        for t,e,d,start,ori in us:
            t1=t+update(packed,d[:q],e[:q],GROUP,4.)
            gs.append(score(t1,xt,rt)-start)
            raw.append(outcomes(t1,xt,yt)-ori)
        for j,(a,g,t,f) in enumerate(states):
            if q!=8 and g not in (0,10):continue
            rows.append(dict(arm=a,g=g,q=q,seed=s,w=w,updater=float(np.mean(gs,axis=0)[j]),
                      gain_components=np.mean(raw,axis=0)[j].tolist(),policy=outcomes(t,xt,yt).tolist()))
    return rows

def run(p,stage,version):
    ptrain=bank(p,'train')
    if stage=='pilot':
        padapt=ptest=bank(p,'pilot')
        weights=(.25,);seeds=(9919,18427,20593,33121,55487)
    else:
        padapt,ptest=bank(p,'adapt'),bank(p,'test');weights=W;seeds=SEEDS
    out=[];snap=[]
    snapfile=D/'results'/f'competence_{stage}_{version}_{p}_state.json'
    transfer={}
    if stage=='locked' and p!=31:
        tfile=D/'results'/f'competence_{stage}_{version}_31_state.json'
        t=json.loads(tfile.read_text(encoding='utf8'))
        transfer={(r['seed'],r['w']):np.array(r['h']['recursive'][-1][1]) for r in t['roots']}
    for w in weights:
        for s in seeds:
            hist=evolve(p,w,s,ptrain,version)
            snap.append(dict(w=w,seed=s,h={a:[(t.tolist(),f.tolist()) for t,f in h] for a,h in hist.items()}))
            out+=evaluate(p,w,s,hist,padapt,ptest,transfer.get((s,w)))
        print(p,stage,w,'complete',flush=True)
    save(snapfile,dict(p=p,roots=snap,train_sha=ptrain[2]))
    save(snapfile.with_name(snapfile.name.replace('_state','_scores')),dict(p=p,rows=out,adapt_sha=padapt[2],test_sha=ptest[2]))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('pilot','locked'))
    ap.add_argument('--mod',nargs='+',type=int,default=(31,))
    ap.add_argument('--version',choices=('ridge','es'),default='ridge')
    a=ap.parse_args()
    for p in a.mod:run(p,a.stage,a.version)

