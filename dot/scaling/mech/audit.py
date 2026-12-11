"""Audit exact Fourier circuits and causal interventions for every saved model."""
from pathlib import Path
import sys, math, json, argparse, hashlib
import numpy as np
import torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from run_scale import P,SEEDS,T,split

def atomic(path,d):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(d,allow_nan=False,separators=(',',':')),encoding='utf8')
    t.replace(path)

def score(z,y,p):
    y=y.unsqueeze(-1)
    correct=z.gather(-1,y)
    top=z.argmax(-1,keepdim=True)
    rank=1+(z>correct).sum(-1)
    other=z.scatter(-1,y,-float('inf')).amax(-1)
    return torch.stack([(top==y).float().squeeze(-1),(torch.logsumexp(z,dim=-1)-correct.squeeze(-1)),
                        (rank<=5).float(),1/rank.float(),correct.squeeze(-1)-other,
                        (top-y).remainder(p).minimum((y-top).remainder(p)).float().squeeze(-1)],-1)

def basis(p,k,dev):
    a=2*math.pi*torch.arange(p,device=dev,dtype=torch.float64)[None,:]*k[:,None]/p
    return torch.stack((a.cos(),a.sin()),-1)*math.sqrt(2/p)
def project(E,k):
    u=basis(E.shape[1],k,E.device).to(E.dtype)
    return u@(u.transpose(1,2)@E)
def logits(X,E,U):
    ii=torch.arange(len(E),device=E.device)[:,None]
    return 2*((E[ii,X[...,0]]*E[ii,X[...,1]])@U)
def prof(E,U):
    p=E.shape[1]
    e=E.double();u=U.double()
    ef=torch.fft.fft(e,dim=1)/p
    uf=torch.fft.fft(u,dim=2)/p
    ee=e.transpose(1,2)@e/p
    uc=u-u.mean(-1,keepdim=True)
    uu=(uc@uc.transpose(1,2))/p
    total=4*(ee.square()*uu).sum((-1,-2))
    coeff=2*(ef.square()*uf[:,:,(-torch.arange(p,device=e.device))%p].transpose(1,2)).sum(-1)
    coeff[:,0]=0.
    Epow=ef.abs().square().sum(-1)
    Upow=uf.abs().square().sum(1)
    vals=(torch.fft.ifft(coeff,dim=-1)*p).real
    assert torch.isfinite(vals).all()
    variance=coeff.abs().square().sum(-1)
    assert (variance<=total+1e-11).all() and (total>0).all()
    return coeff,vals,total,variance,Epow,Upow
def logits_wave(c,k,p):
    phi=torch.arange(p,device=c.device,dtype=torch.float64)[None,:]*k[:,None]*2*math.pi/p
    return 2*(c[:,None]*torch.exp(1j*phi)).real
def validate_direct(p,E,U,v):
    # Independently enumerate the p^2 operand pairs, but only at three fixed output residuals.
    e,u=E[0].double(),U[0].double()
    a=torch.arange(p,device=E.device)
    out=[]
    uc=u-u.mean(-1,keepdim=True)
    for residual in (0,1,p//3):
        h=0.
        for b in a.split(96):
            ea=(e[b,None,:]*e[None,:,:]).reshape(-1,e.shape[-1])
            cls=(b[:,None]+a[None,:]-residual).remainder(p).flatten()
            h+=float(2*(ea*uc[:,cls].T).sum())
        out.append(abs(h/(p*p)-float(v[0,residual])))
    assert max(out)<=5e-11,(p,out)
    return max(out)

@torch.no_grad()
def audit(path,ds,dev,do_exact):
    b=torch.load(path,weights_only=True,map_location=dev)
    p=b['modulus'];labels=b['labels'];n=len(labels);kind=b['kind']
    E,U=b['E'],b['U']
    assert E.shape==(n,p,48) and U.shape==(n,48,p)
    ti=torch.tensor([SEEDS.index(s) for s,_ in labels],device=dev)
    test=torch.stack([ds[s][1] for s in SEEDS])[ti]
    packet=torch.stack([ds[s][2] for s in SEEDS])[ti]
    k=torch.tensor([int(a[-1]) if isinstance(a,str) and a[-1] in '17' else 1 for _,a in labels],device=dev)
    rival=8-k
    other=torch.full_like(k,3)
    coef,profile,total,var,EP,UP=prof(E,U)
    ii=torch.arange(n,device=dev)
    tcoef=coef[ii,k];rcoef=coef[ii,rival]
    wt=logits_wave(tcoef,k,p).float()
    exact=validate_direct(p,E,U,profile) if do_exact else None
    pro=[project(E,q) for q in (k,rival,other)]
    norms=torch.stack([v.flatten(1).norm(dim=-1) for v in pro],-1)
    mn=norms.min(-1).values/norms.clamp_min(1e-8).max(-1).values
    tick=norms.min(-1).values
    matched=[E-v*(tick/norms[:,i].clamp_min(1e-8))[:,None,None] for i,v in enumerate(pro)]
    variants=['full','all_triads','without_triads','without_target_triad','target_triad_only','target_input_only',
              'delete_target_input','delete_rival_input','delete_off_input',
              'match_delete_target','match_delete_rival','match_delete_off','swap_paired_triads']
    base={a:torch.zeros((n,6),device=dev) for a in variants}
    grouped=torch.zeros((n,6,4),device=dev)
    count=torch.zeros((n,6),device=dev)
    valid=['live','shuffle']
    swap=[labels.index([s,('shuffle' if a.startswith('live') else 'live')+a[-1]])
          if isinstance(a,str) and a.startswith(tuple(valid)) else i for i,(s,a) in enumerate(labels)]
    errors=[]
    few=test[:,:min(512,test.shape[1])]
    for xy in few.split(64,dim=1):
        y=xy.sum(-1)%p
        res=(y[...,None]-torch.arange(p,device=dev))%p
        f=logits(xy,E,U)
        zp=torch.gather(profile.float()[:,None,:].expand(n,len(xy[0]),p),-1,res)
        t_z=torch.gather(wt[:,None,:].expand_as(zp),-1,res)
        swap_z=torch.gather(profile[swap].float()[:,None,:].expand_as(zp),-1,res)
        z0=logits(xy,pro[0],U)
        z1=logits(xy,E-pro[0],U)
        if not errors:
            ids=torch.arange(n,device=dev)[:,None]
            e0=pro[0];e1=E-e0
            cross=2*((e0[ids,xy[...,0]]*e1[ids,xy[...,1]]+e1[ids,xy[...,0]]*e0[ids,xy[...,1]])@U)
            err=float((f-z0-z1-cross).abs().max())
            assert err<1e-3,err
            errors.append(err)
        objs=[f,zp,f-zp,f-t_z,t_z,z0,z1,logits(xy,E-pro[1],U),logits(xy,E-pro[2],U),
              *[logits(xy,v,U) for v in matched],f-zp+swap_z]
        for name,z in zip(variants,objs):
            base[name]+=score(z,y,p).sum(1)
        packet_tokens=packet.reshape(n,1,-1)
        share=(xy[:,:,:,None]==packet_tokens[:,:,None,:]).any(dim=-1).sum(dim=-1)
        sr=(y[...,None]==(packet.sum(-1)%p)[:,None,:]).any(dim=-1)
        pr=(f/T).softmax(-1)
        phi=res*(2*math.pi/p)
        mom=(pr*((phi*k[:,None,None]).cos()-(phi*rival[:,None,None]).cos())).sum(-1)
        sc=score(f,y,p)
        ob=torch.stack((sc[:,:,0],sc[:,:,1],mom,sc[:,:,4]),dim=-1)
        for j,w in enumerate([share==0,share==1,share==2,sr,~sr,torch.ones_like(sr)]):
            count[:,j]+=w.sum(-1)
            grouped[:,j]+=(ob*w[:,:,None]).sum(1)
    pk=logits(packet,E,U)
    ps=(pk/T).softmax(-1)
    pr=(packet.sum(-1)[...,None]-torch.arange(p,device=dev))%p
    phi=pr*(2*math.pi/p)
    pm=(ps*((phi*k[:,None,None]).cos()-(phi*rival[:,None,None]).cos())).sum(-1)
    pkt_ab=(logits(packet,E-pro[0],U)/T).softmax(-1)
    pkt_off=(logits(packet,E-pro[2],U)/T).softmax(-1)
    def pmom(q):
        return (q*((phi*k[:,None,None]).cos()-(phi*rival[:,None,None]).cos())).sum(-1).mean(-1)
    struct=torch.stack((var/total,2*tcoef.abs().square()/var.clamp_min(1e-16),
        2*EP[ii,k]/EP.sum(-1),2*UP[ii,k]/UP.sum(-1),2*tcoef.real,2*rcoef.real,
        2*tcoef.imag,2*rcoef.imag,profile[:,0]-profile[:,1:].amax(-1),
        wt[:,0]-wt[:,1:].amax(-1),total.sqrt(),tick, mn,
        (pk-pk.mean(-1,keepdim=True)).square().mean((-1,-2)).sqrt(),pm.mean(-1),
        (pmom(ps)-pmom(pkt_ab)),(pmom(ps)-pmom(pkt_off)),
        profile[:,0], profile[:,-1]),
        dim=-1).cpu().tolist()
    row_metrics={k:(v/len(few[0])).cpu().tolist() for k,v in base.items()}
    gp=grouped.cpu().tolist()
    counts=count.cpu().tolist()
    co=torch.view_as_real(coef).cpu().tolist()
    return [dict(kind=b['kind'],p=p,step=b['step'],seed=s,arm=a,metrics={name:v[i] for name,v in row_metrics.items()},
                 structure=struct[i],strata=gp[i],counts=counts[i],coeff=co[i]) for i,(s,a) in enumerate(labels)],exact,max(errors)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mod',type=int,nargs='+',default=P);ap.add_argument('--live',action='store_true')
    arg=ap.parse_args()
    dev=torch.device('cuda');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for p in arg.mod:
        ds={s:split(p,s,dev) for s in SEEDS}
        files=sorted((D/'checkpoints').glob(f'*_{p}_*.pt'))
        if arg.live:files=[f for f in files if f.name.startswith('lineage')]
        assert len(files)==(10 if arg.live else (25 if p<499 else 29)),(p,len(files))
        rows=[];err=[];check=[]
        for j,path in enumerate(files):
            a,b,c=audit(path,ds,dev,j==0)
            rows.extend(a);err.append(c)
            if b is not None:check.append(b)
        assert len(rows)>0
        atomic(D/f'{"live" if arg.live else "audit"}_{p}.json',dict(p=p,rows=rows,
               max_direct=max(check),max_cross=max(err),
               score_names=['accuracy','ce','top5','mrr','margin','circular_error'],
               structure_names=['triad_variance_share','target_share_of_triads','target_input_energy_share','target_output_energy_share',
               'target_cos_amplitude','rival_cos_amplitude','target_sin_amplitude','rival_sin_amplitude','all_triads_zero_margin','target_zero_margin',
               'full_centered_logit_rms','matched_delete_embedding_norm','min_over_max_norm','packet_centered_logit_rms',
               'packet_fourier','packet_marker_target_ablate_drop','packet_marker_off_ablate_drop','diag_zero_value','diag_minus1_value'],
               strata_names=['seen_0_tokens','seen_1_token','seen_2_tokens','seen_residue','unseen_residue','all'],
               strata_value_names=['accuracy_sum','ce_sum','marker_sum','margin_sum']))
        print(p,len(rows),max(check),max(err),flush=True)


