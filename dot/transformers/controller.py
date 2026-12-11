"""Two learned states per lineage; the inherited neural update map updates both."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
D=Path(__file__).resolve().parent
MODS=(31,61,127,251,499,997)
WS=(0.,.25,1.)
SEEDS=(83,151,229,383,727)
G=10
Q=8
ARMS=('recursive','fixed_meta','first_order','frozen')
K=12
TH=(4,K)
PH=(6,4)
NQUERIES=(3*2*Q*4+4)*K
def save(name,x):
    f=D/'results'/name
    f.parent.mkdir(exist_ok=True)
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(f)
def load(p,part):
    f=D/'bank'/f'{part}_{p}.json'
    b=f.read_bytes()
    j=json.loads(b);assert j['part']==part and j['p']==p
    x=np.array([r['context'] for r in j['rows']])
    y=np.array([r['score'] for r in j['rows']])
    assert x.shape==(10,4) and y.shape==(10,K,3) and np.isfinite(y).all()
    return (x,y,[r['seed'] for r in j['rows']],hashlib.sha256(b).hexdigest())
def soft(x):
    x=x-x.max(-1,keepdims=True)
    z=np.exp(x);return z/z.sum(-1,keepdims=True)
def score(t,x,y,p,w):
    pi=soft(np.einsum('nd,...dk->...nk',x,t))
    raw=np.einsum('...nk,nkf->...f',pi,y)/len(x)
    r=-y[...,1]/np.log(p)+.15*w*np.tanh(y[...,2]/.2)
    util=np.einsum('...nk,nk->...',pi,r)/len(x)
    return util,raw
def std_z(v):
    return v / np.sqrt(np.mean(v**2)+1e-14)
def apply(phi,ev,eps,step,w):
    # Phi is a small neural map from measured advantage features to direction weights.
    # RMS trust region is identical for fixed and learned maps (not a learned step size).
    z=std_z(ev);az=np.abs(z)
    feat=np.stack([np.ones_like(z), np.minimum(az,3), np.minimum(az**2,6)/2,
                   np.tanh(az), np.full_like(z,w), np.log10(1e-8+np.sqrt(np.mean(ev**2)))*np.ones_like(z)/6],-1)
    if phi is None: weights=z
    else:
        hidden=np.tanh(feat@phi)
        # Signed nonlinear utility, followed by a shared norm/trust-region constraint.
        weights=z+.90*np.tanh(hidden.sum(-1))*np.tanh(2*z)
    grad=np.tensordot(weights,eps,axes=1)
    rms=float(np.sqrt(np.mean(grad**2)))
    return np.zeros_like(grad) if rms<1e-10 else grad*(step/rms)
def evolve(p,w,s,b):
    x,y,_,_=b
    prng=np.random.default_rng(p*37331+s*1237+101)
    init=prng.normal(0,.14,size=TH)
    phi0=prng.normal(0,.10,size=PH)
    state={k:(init.copy(),phi0.copy()) for k in ARMS}
    trace=[]
    for g in range(G+1):
        for a,(theta,phi) in state.items():
            trace.append(dict(g=g,arm=a,theta=theta.tolist(),phi=phi.tolist(),charged_oracle_queries=g*NQUERIES))
        if g==G:break
        # Per-generation random numbers are paired across arms and scalar objectives.
        U,V=prng.permutation(len(x))[:8].reshape(2,4)
        e=prng.standard_normal((Q,)+TH)
        e2=prng.standard_normal((Q,)+TH)
        ep=prng.standard_normal((Q,)+PH)
        stock=prng.normal(0,.20,size=TH)
        stock_v=float(score(stock,x[V],y[V],p,w)[0])
        qplus=score(stock+.20*e2,x[U],y[U],p,w)[0]
        qminus=score(stock-.20*e2,x[U],y[U],p,w)[0]
        delta=qplus-qminus
        for a,(theta,phi) in state.items():
            tplus=score(theta+.20*e,x[U],y[U],p,w)[0]
            tminus=score(theta-.20*e,x[U],y[U],p,w)[0]
            phip=phi+.20*ep;phim=phi-.20*ep
            plus=np.stack([stock+apply(f,delta,e2,.60,w) for f in phip])
            minus=np.stack([stock+apply(f,delta,e2,.60,w) for f in phim])
            vp=score(plus,x[V],y[V],p,w)[0]-stock_v
            vm=score(minus,x[V],y[V],p,w)[0]-stock_v
            tnew=theta+apply(phi,tplus-tminus,e,.60,w) if a!='frozen' else theta
            if a in ('recursive','fixed_meta'):
                f=phi if a=='recursive' else None
                pnew=np.clip(phi+apply(f,vp-vm,ep,.25,w),-1.5,1.5)
            else:pnew=phi
            state[a]=tnew,pnew
            row=next(r for r in reversed(trace) if r['arm']==a)
            row.update(training_probe_indices=U.tolist(),training_score_indices=V.tolist(),theta_probe_diff=(tplus-tminus).tolist(),
                       meta_probe_plus=vp.tolist(),meta_probe_minus=vm.tolist(),stock_probe_diff=delta.tolist())
    for row in trace:
        if row['arm'] in ('first_order','frozen'):assert np.array_equal(row['phi'],phi0)
        if row['arm']=='frozen':assert np.array_equal(row['theta'],init)
    return trace
def do_train(p):
    b=load(p,'train')
    runs=[]
    for w in WS:
        for s in SEEDS:runs.append(dict(seed=s,weight=w,trace=evolve(p,w,s,b)))
    save(f'lineages_{p}.json',dict(p=p,train_bank_sha256=b[-1],train_task_seeds=b[-2],runs=runs))
    print('learned states saved',p,flush=True)
def do_test(p):
    b0,b1,b2=[load(p,a) for a in ('train','adapt','test')]
    assert sum(len(b[-2]) for b in (b0,b1,b2))==len(set(s for b in (b0,b1,b2) for s in b[-2]))
    d=json.loads((D/'results'/f'lineages_{p}.json').read_text())
    assert d['train_bank_sha256']==b0[-1]
    xa,ya=b1[:2];xt,yt=b2[:2]
    out=[]
    for r in d['runs']:
        s,w=r['seed'],r['weight']
        rng=np.random.default_rng(63123+p*5371+s*7919)
        trials=[]
        for j in range(12):
            stock=rng.normal(0,.20,size=TH)
            e=rng.standard_normal((Q,)+TH)
            U=rng.permutation(len(xa))[:4]
            delta=score(stock+.20*e,xa[U],ya[U],p,w)[0]-score(stock-.20*e,xa[U],ya[U],p,w)[0]
            orig=score(stock,xt,yt,p,w)[0]
            ref=score(stock+apply(None,delta,e,.6,w),xt,yt,p,w)[0]-orig
            trials.append((stock,e,delta,orig,ref))
        for q in r['trace']:
            t=np.array(q['theta']);f=np.array(q['phi'])
            util,raw=score(t,xt,yt,p,w)
            gains=[float(score(stock+apply(f,delta,e,.60,w),xt,yt,p,w)[0]-orig) for stock,e,delta,orig,_ in trials]
            out.append(dict(seed=s,weight=w,arm=q['arm'],g=q['g'],utility=float(util),accuracy=float(raw[0]),ce=float(raw[1]),
                            causal=float(raw[2]),updater_gain=float(np.mean(gains)),fixed_gain=float(np.mean([u[-1] for u in trials])),
                            trial_gains=gains,oracle_queries=q['charged_oracle_queries']))
    save(f'scores_{p}.json',dict(p=p,adapt_sha256=b1[-1],test_sha256=b2[-1],rows=out))
    print('held-out scored',p,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('train','test'));a.add_argument('--mod',nargs='+',type=int,default=MODS)
    q=a.parse_args()
    for p in q.mod:
        (do_train if q.stage=='train' else do_test)(p)

