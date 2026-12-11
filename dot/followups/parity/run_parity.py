"""Run a matched, fresh-weight three-Fourier-coordinate inheritance test."""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from run_recipe_rsi import split, distinct_packet, optimize, MOD
from run_rsi_v4 import Batched, T, atomic

FREQ = (2,5,11)
PAT = np.array(list(itertools.product((-1,1), repeat=3)), dtype=int)
BIT = PAT.prod(axis=1)
SPLITS = (731290,731291,731292)
SEEDS = (17,23,29,31,37)
REGULAR = ('live','static','source_erased')
CAUSAL = ('live_target','live_off','static_target','static_off')
LR_INDEX, WD_INDEX = 4,3
STEPS = 100
AMP = .006
TRUE = .22

def design_audit():
    for bit in [-1,1]:
        q=PAT[BIT==bit,:]
        for ii in itertools.combinations(range(3),2):
            assert len(np.unique(q[:,ii],axis=0))==4
    c=np.arange(MOD)
    waves=np.sin((2*np.pi/MOD)*c[:,None]*np.array(FREQ))
    q = (1-TRUE)/(MOD-1) + AMP*PAT @ waves.T
    q[:,0]=TRUE
    assert np.all(q>0) and np.all(q.argmax(1)==0)
    assert np.max(np.abs(q.sum(1)-1))<1e-14
    assert np.max(np.abs(q[:,np.r_[0,MOD-1:0:-1]]-q[::-1]))<1e-14
    np.testing.assert_allclose(((q[:,1:]-(1-TRUE)/(MOD-1))**2).sum(1),
             np.full(8, AMP**2*3*MOD/2), atol=1e-14)
    h=-(q*np.log(q)).sum(1)
    np.testing.assert_allclose(np.sort(h[BIT<0]),np.sort(h[BIT>0]),atol=1e-14)
    return dict(source_wrong_min=float(q[:,1:].min()),source_wrong_max=float(q[:,1:].max()),
                source_right=TRUE,source_entropy_range=[float(h.min()),float(h.max())],
                marginal_max_difference=0., positive_or_negative_patterns=4)

def basis(y, k=FREQ, dtype=torch.float32):
    c=torch.arange(MOD, device=y.device)
    r=(y[...,None]-c)%MOD
    scale=torch.as_tensor(k,dtype=dtype,device=y.device)*(2*math.pi/MOD)
    return (r[...,None].to(dtype)*scale).sin()

def source(x_rows, dev, erase=False):
    y=x_rows.sum(-1)%MOD
    u=basis(y,dtype=torch.float64)
    s=torch.tensor(PAT,dtype=u.dtype,device=dev)
    if erase: s[:,2]=0
    out=torch.einsum('brck,pk->bprc',u,s)*AMP+(1-TRUE)/(MOD-1)
    out=out.masked_fill(F.one_hot(y,MOD)[:,None].bool(),TRUE).float()
    assert (out.argmax(-1)==y[:,None]).all()
    assert torch.max((out.sum(-1)-1).abs())<1e-6
    if erase:
        assert torch.equal(out[:,::2],out[:,1::2])
    return out

def transplant(p,y,k):
    # Each sister has the opposite planted third sign, not necessarily an opposite evolved coefficient.
    ans=F.one_hot(y,MOD)[:,None].bool()
    right=(p*ans).sum(-1,keepdim=True)
    ref=p.log().masked_fill(ans,0)
    u=basis(y,(k,)).squeeze(-1)[:,None].masked_fill(ans,0)
    other=ref[:,np.arange(8)^1]
    change=((other-ref)*u).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True)
    adj=(ref+change*u).masked_fill(ans,-torch.inf)
    out=adj.softmax(-1)*(1-right)+ans*right
    actual=((out.log().masked_fill(ans,0)-other)*u).sum(-1)
    assert actual.abs().max()<1.5e-4
    assert torch.equal((out*ans).sum(-1,keepdim=True),right)
    return out

@torch.no_grad()
def readouts(m,te,packed,dev):
    z=m(te)
    y=te.sum(-1)%MOD
    weights=basis(y)
    p=z.div(T).softmax(-1)
    marker=lambda x,a: torch.einsum('brc,rck->bk',x,a)*2/(x.shape[-2]*MOD)
    held=marker(p,weights)
    zmark=marker(z,weights)
    we=basis(packed.sum(-1)%MOD)
    ps=m(packed.reshape(-1,2)).reshape(len(z),len(SEEDS),5,MOD)
    B=len(z)//len(SEEDS)
    own=ps[torch.arange(len(z), device=dev),torch.arange(len(SEEDS),device=dev).repeat_interleave(B)]
    pp=own.div(T).softmax(-1)
    w=we.repeat_interleave(B,dim=0)
    sent=torch.einsum('brc,brck->bk',pp,w)*2/(5*MOD)
    signed=[]; deletions=[]
    E,U=m.w
    idx=torch.tensor(FREQ,device=dev)
    Ef=torch.fft.fft(E[:,:MOD],dim=1)/MOD
    Uf=torch.fft.fft(U,dim=-1)/MOD
    triad=-4*(Ef[:,idx,:].square()*Uf[:,:,(-idx)%MOD].transpose(1,2)).sum(-1).imag
    neg=z.log_softmax(-1).gather(-1,y[None,:,None].expand(len(z),-1,-1))
    acc=(z.argmax(-1)==y).float().mean(-1)
    return pp,torch.cat([held,zmark,sent,triad,acc[:,None],-neg.mean((1,2))[:,None]],-1).cpu().numpy()

def run(splitid,dev,verify=False):
    pool,train,valid,test=split(splitid)
    rank={tuple(a):i for i,a in enumerate(train)}
    choices=[distinct_packet(pool,np.random.default_rng(splitid+seed*10007).permutation(len(pool))) for seed in SEEDS]
    px=torch.as_tensor(np.array([pool[list(t)] for t in choices]),device=dev)
    tr,te = [torch.as_tensor(a,device=dev) for a in (train,test)]
    assert len({tuple(sorted(x)) for x in test} & {tuple(sorted(x)) for x in train})==0
    assert all(len(set(list(px[i].sum(-1).cpu().numpy()%MOD)))==5 for i in range(len(SEEDS)))
    true=source(px,dev)
    erased=source(px,dev,True)
    rows=[]; prev={}; slot=[]
    for generation in range(1,11):
        begin=time.perf_counter()
        packets={'live':prev.get('live',true),'static':true,'source_erased':prev.get('source_erased',erased)}
        if generation==6:
            y=px.sum(-1)%MOD
            for arm in CAUSAL:
                branch,mode=arm.rsplit('_',1)
                packets[arm]=transplant(prev['live'] if branch=='live' else prev['static'],y,11 if mode=='target' else 8)
            # Static G6 is fed the original founder; train a distinct sham on the G5 replay student's real packet.
            packets['static_sham']=prev['static']
        arms=list(packets)
        xin=torch.stack(list(packets.values()),dim=1).reshape(-1,5,MOD)
        keys=[(i,seed,arm,j) for i,seed in enumerate(SEEDS) for arm in arms for j in range(8)]
        specs=[(LR_INDEX,WD_INDEX,[rank[tuple(pool[h])] for h in choices[i]]) for i,_,_,_ in keys]
        fresh=[781391001+splitid*373+seed*47991+generation*6209 for _,seed,_,_ in keys]
        m=Batched(MOD,fresh,dev,'bilinear')
        optimize(m,fresh,specs,xin,tr,STEPS,dev)
        pp,v=readouts(m,te,px,dev)
        if verify and generation==1:
            with torch.no_grad():
                a=torch.arange(MOD,device=dev)
                xy=torch.cartesian_prod(a,a)
                r=(xy.sum(-1)[:,None]-a)%MOD
                sine=basis(xy.sum(-1)%MOD,dtype=torch.float64)
                E,U=(w[:8].double() for w in m.w)
                grid=2*((E[:,xy[:,0]]*E[:,xy[:,1]])@U)
                check=torch.einsum('mrc,rck->mk',grid,sine)*2/(MOD**3)
                ii=torch.tensor(FREQ,device=dev)
                eh=torch.fft.fft(E[:,:MOD],dim=1)/MOD
                uh=torch.fft.fft(U,dim=-1)/MOD
                exact=-4*(eh[:,ii,:].square()*uh[:,:,(-ii)%MOD].transpose(1,2)).sum(-1).imag
                err=float((exact-check).abs().max())
                rawerr=float(np.max(np.abs(check.cpu().numpy()-v[:8,9:12])))
                print('Exact triad vs direct float64 grid; stored float32:',err,rawerr,flush=True)
                assert err<1e-12 and rawerr<2e-7
        reshaped=pp.reshape(len(SEEDS),len(arms),8,5,MOD)
        prev={a:reshaped[:,i].clone() for i,a in enumerate(arms)}
        assert torch.max((prev['source_erased'][:,::2]-prev['source_erased'][:,1::2]).abs())<=1e-7
        names=('held','held_logits','packet','triad')
        for (i,s,a,j),r in zip(keys,v.tolist()):
            rows.append(dict(seed=s,arm=a,g=generation,pattern=PAT[j].tolist(),bit=int(BIT[j]),
                             **{k:r[3*j0:3*j0+3] for j0,k in enumerate(names)},accuracy=r[-2],ce=r[-1]))
        secs=time.perf_counter()-begin;slot.append(secs)
        print(f'{splitid} G{generation} {len(keys)} children {secs:.2f}s',flush=True)
    return {'rows':rows,'times':slot,'tr':len(tr),'te':len(te),'validation':len(valid),
            'packets':px.cpu().tolist(),'seed_blocks':list(SEEDS),'split':splitid}

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--splits',nargs='*',type=int,default=SPLITS)
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    torch.set_num_threads(2)
    if args.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    audit=design_audit()
    for split_id in args.splits:
        a=run(split_id,torch.device(args.device),args.verify)
        if args.verify:
            old=json.loads((HERE/f'raw_{split_id}.json').read_text())['result']
            assert a['rows']==old['rows']
            print('All raw metric rows identical to stored run:',len(a['rows']),flush=True)
        else:
            atomic(HERE/f'raw_{split_id}.json',{'audit':audit,'result':a,'torch':torch.__version__})

