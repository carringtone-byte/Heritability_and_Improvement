"""Offline dose audit: exact bilinear frequency paths, causal ablations, matched norms, and margins."""
import argparse,json,math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from run_recipe_rsi import MOD,measure
from run_rsi_v4 import Batched,modes,atomic

def get(z,y):
    y=y.expand(z.shape[0],-1)
    correct=z.gather(-1,y[...,None]).squeeze(-1)
    other=z.clone();other.scatter_(-1,y[...,None],float('-inf'))
    margin=correct-other.amax(-1)
    return (z.argmax(-1)==y), (-z.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)).mean(-1),margin

def gather_cos(z,y,k):
    R=z.size(0)
    d=(y[:,None]-torch.arange(MOD)[None,:])*(2*math.pi/MOD)
    q=d[None,:,:]*k[:,None,None]
    return 2*(z*q.cos()).mean((1,2))

def analyze(p,checkroot):
    spec=json.loads((p/'design.json').read_text()); te=torch.tensor(spec['test']);y=te.sum(-1)%MOD
    selected=checkroot/p.name
    ok=json.loads((selected/'replay_check.json').read_text())
    assert list(map(int,ok['stage_max_abs']))==list(range(1,11))
    rows=[]
    for g in range(1,11):
        d=torch.load(selected/f'g{g:02d}.pt',weights_only=True,map_location='cpu')
        keys=d['keys']; R=len(keys); gate=torch.tensor([x[1] for x in keys])
        m=Batched(MOD,[0]*R,'cpu','bilinear');m.load_state_dict(d['weight'])
        with torch.no_grad():
            E,U=m.w; v=E[:,:MOD]
            b=torch.stack([modes(MOD,ix,'cpu') for ix in range(1,16)])
            bases=b[gate-1]; rival=b[7-gate]; third=b[2].expand(R,-1,-1)
            projs=[x@(x.transpose(-1,-2)@v) for x in (bases,rival,third)]
            ns=torch.stack([p.norm(dim=(1,2)) for p in projs],dim=-1)
            scale=ns.min(-1).values
            embed=lambda w:torch.cat((w,E[:,MOD:]),dim=1)
            z=m(te); good, ce, margin=get(z,y)
            frozen=[[r['accuracy'],r['ce']] for r in d['metrics']]
            ex=torch.tensor(frozen)
            assert (good.float().mean(-1)-ex[:,0]).abs().max()<=1/len(te)+1e-6
            assert (ce-ex[:,1]).abs().max()<1e-4
            own=m(te,emb=embed(projs[0]))
            rest=m(te,emb=embed(v-projs[0]))
            rival_removed=m(te,emb=embed(v-projs[1]))
            cross=z-own-rest
            # Exact full-domain character coefficient at (k,k,-k).
            ef=torch.fft.fft(v,dim=1)/MOD
            uf=torch.fft.fft(U,dim=-1)/MOD
            kk=torch.arange(1,16)
            diagonal=2*(ef[:,kk].square()*uf[:,:,MOD-kk].transpose(1,2)).sum(-1)
            tri_power=diagonal.abs().square();norm=tri_power.sum(-1).clamp_min(1e-20)
            pr=tri_power/norm[:,None]
            effective=(-(pr*pr.clamp_min(1e-12).log()).sum(-1)).exp()
            idx=torch.arange(R)
            designate_real=2*diagonal[idx,gate-1].real
            rival_real=2*diagonal[idx,7-gate].real
            # Directly check exact Fourier identity on the same distribution and model.
            if g in (1,10):
                xy=torch.cartesian_prod(torch.arange(MOD),torch.arange(MOD))
                mm=Batched(MOD,[0],'cpu','bilinear')
                rs=sorted(set([0,R-1]))
                for i in rs:
                    mm.load_state_dict({k:x[i:i+1] for k,x in d['weight'].items()})
                    base=gather_cos(mm(xy),xy.sum(-1)%MOD,gate[i:i+1])[0]
                    assert abs(float(base-designate_real[i]))<2e-5,(g,i,float(base),float(designate_real[i]))
            aux={}
            for name,z0 in [('own',own),('rest',rest),('rival_removed',rival_removed),('own_rest_no_cross',own+rest)]:
                 ok0,ce0,m0=get(z0,y)
                 aux[name]=(ok0.float().mean(-1),ce0-ce,((~good)&ok0).sum(-1),(good&(~ok0)).sum(-1),m0.mean(-1))
            equal=[]
            for j,o in enumerate(projs):
                edit=o*(scale/ns[:,j].clamp_min(1e-12))[:,None,None]
                assert (edit.norm(dim=(1,2))-scale).abs().max()<1e-5
                _,c,_=get(m(te,emb=embed(v-edit)),y)
                equal.append(c-ce)
            cm=[gather_cos(a,y,gate) for a in (z,own,rest,cross)]
            assert (cm[0]-cm[1]-cm[2]-cm[3]).abs().max()<1e-5
            packet_true=[];packet_spect=[]
            radi=torch.arange(5)
            for i in range(R):
                lab=torch.tensor(spec['pool'])[d['packetix'][i]].sum(-1)%MOD
                qp=d['incoming'][i]; angles=2*math.pi*gate[i]*(lab[:,None]-torch.arange(MOD)[None,:])/MOD
                lr=8-int(gate[i]);rangle=2*math.pi*lr*(lab[:,None]-torch.arange(MOD)[None,:])/MOD
                packet_true.append(float(qp[radi,lab].mean()))
                packet_spect.append(float((qp*(angles.cos()-rangle.cos())).sum(-1).mean()))
            for i,(s,k,r,arm) in enumerate(keys):
                q=d['metrics'][i]
                other=8-k
                chosen=pr[i,k-1]
                rows.append(dict(g=g,seed=s,k=k,restart=r,arm=arm,clean=float(good[i].float().mean()),
                    clean_ce=float(ce[i]),mode_causal=q['causal'],heldout_margin=float(margin[i].mean()),
                    dominant_triad=int(pr[i].argmax())+1,matched_triad_share=float(chosen),effective_triads=float(effective[i]),
                    matched_triad_cos=float(designate_real[i]),rival_triad_cos=float(rival_real[i]),
                    triad_power=pr[i].tolist(),heldout_parts=[float(a[i]) for a in cm],
                    packet_true=packet_true[i],packet_discriminative=packet_spect[i],
                    embedding_target_fraction=float(ns[i,0].square()/v[i].square().sum()),
                    equal_norm=[float(a[i]) for a in equal],n_test=len(y),
                    interventions={a:dict(zip(('acc','delta_ce','rescues','losses','margin'),[float(t[i]) for t in v0])) for a,v0 in aux.items()}))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    torch.set_num_threads(3);root=Path('blend_mech')
    out=analyze(a.run,root/'checkpoints')
    atomic(root/f'{a.run.name}_dose_audit.json',dict(source=str(a.run),rows=out))
    print(a.run.name,'verified offline mechanism',len(out),flush=True)
if __name__=='__main__':main()
