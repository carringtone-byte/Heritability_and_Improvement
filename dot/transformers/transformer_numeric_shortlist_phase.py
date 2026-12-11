"""Can embedding-mode interventions move a broad distribution before exact arithmetic?"""
from collections import defaultdict
import json,math
import numpy as np
import torch
from transformer_numeric_causal_census import OUT,BASE,ArithmeticTransformer,split,sha,subset,label,basis,forpart,compose,best_modes
from report_transformer_numeric_causal_census import interval
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.nn import functional as F

def mixed(m,x,ed,kedit=True,vedit=True,side=0):
    p,d,h=m.p,m.d,m.heads; e=m.E
    q=m.q(e[-1]).view(h,-1)
    kk,vv=m.kv(e).reshape(p+1,2,h,-1).unbind(1)
    i,j=x.unbind(-1); ij=torch.stack((i,j,torch.full_like(i,p)),1)
    keys,vals=kk[ij],vv[ij]
    kd,vd=m.kv(ed).reshape(p,2,h,-1).unbind(1)
    use=x[:,side]
    if kedit:keys[:,side]+=kd[use]
    if vedit:vals[:,side]+=vd[use]
    at=((keys*q).sum(-1)/math.sqrt(d//h)).softmax(1)
    return compose(m,(at[...,None]*vals).sum(1))[0]

def metrics(z,z0,y,d,k,p):
    z=z.double();z0=z0.double()
    true=(y+d)%p
    z1=z[:, :p]; orig=z0[:, :p]
    a=z1[torch.arange(len(y)),true]
    rank=1+(z1>a[:,None]).sum(1)+.5*((z1==a[:,None]).sum(1)-1)
    top=min(20,p//5)
    c=torch.fft.rfft(z1)[:,k]; old=torch.fft.rfft(orig)[:,k]
    change=c*old.conj(); change=change / change.abs().clamp_min(1e-10)
    wanted=-2*math.pi/p*k*d
    target=torch.tensor(wanted,dtype=torch.float64)
    relcos=(change*torch.exp(-1j*target)).real
    at=torch.angle(change)
    zg=z1.softmax(1); base=orig.softmax(1).roll(d,1)
    affinity=(zg.sqrt()*base.sqrt()).sum(1)
    # A smooth answer-score improvement remains interpretable when exact top1 is near chance.
    return np.array([float((rank<=1).double().mean()),float((rank<=top).double().mean()),float((1/rank).mean()),
                     float(F.cross_entropy(z1,true)),float(relcos.mean()),float(at.sin().mean()),float(affinity.mean())])

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rows=[json.loads(l) for l in (OUT/'numeric_full.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[r for r in rows if ((r['arm']=='arithmetic' and r['generation'] in [6000,12000] and (r['generation']!=6000 or not r['family'].endswith('12k'))) or
                            (r['family']=='p31_packet_g10' and r['generation'] in [0,10]))]
    out=[]
    for i,r in enumerate(rows):
        p=r['p'];w=BASE/r['path'];assert sha(w)==r['sha256']
        ck=torch.load(w,map_location='cpu',weights_only=True);m=ArithmeticTransformer(p,ck['model']['E'].shape[1],4,'relu').eval();m.load_state_dict(ck['model'])
        tr,va,_=split(p,r['split'],r['fraction'])
        va=subset(va,r['split']+77461,4096);tr=subset(tr,r['split']+8021,1536)
        y=label(va,p)
        ordered=best_modes(m(tr),label(tr,p),p);assert ordered[0]==r['dominant']
        # One eighth of the dominant phase circle gives measurable motion at any modulus.
        k=ordered[0];h=round(p/8)*pow(k,-1,p)%p
        assert 0<h<p
        b1=basis(k,p,m.E);t1=b1@(b1.T@m.E[:p])
        B4=torch.cat([basis(f,p,m.E) for f in ordered[:4]],1);t4=B4@(B4.T@m.E[:p])
        BA=torch.cat([basis(f,p,m.E) for f in ordered[4:8]],1);ta=BA@(BA.T@m.E[:p])
        norm={};outcome=defaultdict(list)
        z0=m(va);base=mixed(m,va,torch.zeros_like(t1));assert torch.allclose(z0,base,atol=3e-4,rtol=5e-5)
        for sign in [-1,1]:
            d=sign*h
            for name,t,kedit,vedit in [('none',t1,False,False),('top1',t1,True,True),('top4',t4,True,True),('top4_reverse',t4,True,True),
                                     ('top4_keys',t4,True,False),('top4_values',t4,False,True),('next4',ta,True,True)]:
                if name=='top4_reverse':
                    ed=t.roll(d,0)-t
                    assert torch.allclose(ed.norm(),(t.roll(-d,0)-t).norm(),rtol=2e-5,atol=1e-6)
                else:ed=t.roll(-d,0)-t
                if kedit or vedit:
                    z=mixed(m,va,ed,kedit,vedit)
                    norm.setdefault(name,[]).append(float(ed[va[:,0]].square().sum(1).mean().sqrt()))
                else:z=z0
                outcome[name].append(metrics(z,z0,y,d,k,p).tolist())
        row={key:r[key] for key in ['family','p','root','mode','generation','arm','path','sha256']}|dict(n=len(va),mode_ordered=ordered[:8],shift=h,norm=norm,arms=outcome)
        out.append(row)
        if (i+1)%15==0:print(i+1,len(rows),flush=True)
    (OUT/'numeric_shortlist_phase.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=['# Can we redirect a broad shortlist before the network can select one answer?','',
           'On original validation pairs (up to 4,096 per root; no held-out rescoring), shift **one operand’s embedding subspace** by a modular displacement that moves the strongest training-selected mode ≈1/8 of a circle in either direction. Shift either the top mode, top four modes, or next four modes by the same modular displacement. For top four, cross the K and V projections to separate routing and content. Keep inputs and all model weights fixed. Unlike substituting an operand token, the partial edit does not look up the actual counterfactual operand or its label. The metric uses the arithmetic counterfactual only for scoring.',
           '',
           'Native output is also scored against the shifted label, which controls for coincidental coverage. Main endpoints are exact redirection, shortlist coverage at k=min(20,floor(p/5)), phase-transport of the strongest output Fourier coefficient relative to its own native phase, and Bhattacharyya affinity between intervened probabilities and the rolled native distribution (larger is better). The opposite rotation of the same four modes is scored against the forward-shift target and has exactly the same global Frobenius norm. Next-four is not norm-matched; actual norms on the changed operand slots are included in the JSON. A nearly uniform model can show high distribution affinity without any useful transport; the no-edit contrast is essential.',
           '',
           '| Calibration modulus / updates | Predicted-shift top1: none / top4 | Shift shortlist: none / top1 / top4 / reverse / next4 | Top4: K only / V only shortlist | Distribution affinity: none / top4 |',
           '|---|---:|---:|---:|---:|']
    by=defaultdict(list)
    for r in out:
        key=(r['p'],r['generation']) if r['arm']=='arithmetic' else (r['arm'],r['generation'])
        by[key].append(r)
    val=lambda rr,arm,metric:float(np.mean([np.mean([v[metric] for v in r['arms'][arm]]) for r in rr]))
    pp=lambda q:f'{q*100:.2f}%'
    keys=[(31,6000),(61,6000),(127,6000),(251,6000),(251,12000),(499,6000),(997,6000)]
    for p,g in keys:
        q=by[p,g]
        f=lambda arms,j:' / '.join(pp(val(q,n,j)) for n in arms)
        lines.append(f'| {p} / {g} | '+f(('none','top4'),0)+' | '+f(('none','top1','top4','top4_reverse','next4'),1)+' | '+f(('top4_keys','top4_values'),1)+' | '+f(('none','top4'),6)+' |')
    lines.extend(['','### Matched root differences on shifted-shortlist coverage',''])
    for p,g in keys:
        q=by[p,g]
        vals=[float(np.mean([v[1] for v in r['arms']['top4']])-np.mean([v[1] for v in r['arms']['none']])) for r in q]
        mu,lo,hi=interval(vals)
        lines.append(f'- {p} / {g}: {mu*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}]; root deltas '+', '.join(f'{x*100:+.2f}' for x in vals)+'.')
    lines.extend(['','### Same-subspace, norm-matched reverse control',''])
    for p,g in keys:
        q=by[p,g]
        vals=[float(np.mean([v[1] for v in r['arms']['top4']])-np.mean([v[1] for v in r['arms']['top4_reverse']])) for r in q]
        mu,lo,hi=interval(vals)
        lines.append(f'- {p} / {g}, forward minus reverse: {mu*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}].')
    lines.extend(['','Final logits do not necessarily rotate as a whole: exact, shortlist, and affinity outcomes must agree before claiming a transported solution. All results are exploratory with three roots per scale.',''])
    (OUT/'Numeric_Shortlist_Phase_Interventions.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(9,4.3),layout='constrained')
    kk=[k for k in keys if k[1]==6000];p=[k[0] for k in kk]
    for a,j,y in zip(axs,[1,6],['Shifted-label shortlist coverage (%)','Affinity to shifted native distribution (%)']):
        for arm in ['none','top1','top4','top4_keys','top4_values','top4_reverse','next4']:
            a.plot(p,[100*val(by[k],arm,j) for k in kk],marker='o',label=arm)
        a.set(xscale='log',xlabel='Modulus',ylabel=y);a.set_xticks(p,[str(v) for v in p]);a.grid(alpha=.22)
    axs[1].legend(fontsize=8)
    fig.savefig(OUT/'Numeric_Shortlist_Phase_Interventions.png',dpi=180);plt.close(fig)
    print('verified',len(out),'models; shortlist report complete',flush=True)
if __name__=='__main__':main()

