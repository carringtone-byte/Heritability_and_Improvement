"""Shared-prefix numeric G1 endpoint module transplantation, no fitting."""
import json,math
import numpy as np
import torch
from pathlib import Path
from torch.nn import functional as F
from transformer_calibration import ArithmeticTransformer,split,label
from transformer_p31_packet_g10 import ROOT,design,read,load
from transformer_numeric_causal_census import OUT,sha,basis
from report_transformer_numeric_causal_census import interval
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLOCKS=(('E',),('q.weight','kv.weight','o.weight'),('a.weight','b.weight'),('u.weight',))
NAMES=('embedding','attention','MLP','readout')
P=31
def packet(z,y,k):
    q=(z.double()/2).softmax(1)
    row=torch.arange(len(y))
    wrong=q.clone();wrong[row,y]=0.
    other=8-k
    theta=(y[:,None]-torch.arange(P)[None,:])* (2*math.pi/P)
    contrast=(k*theta).cos()-(other*theta).cos()
    c=(wrong*contrast).sum(1)
    mass=wrong.sum(1)
    return dict(wrong_mass=float(mass.mean()),
                target_wrong=float(c.mean()),
                target_conditional=float((c/mass.clamp_min(1e-80)).mean()),
                correct_confidence=float(q[row,y].mean()),
                phase_contrast_nats=float((z.double()*contrast).sum(1).mean())/P)

def assay(m,tr,va,k):
    y=label(va,P); z=m(va); a=label(tr,P); zz=m(tr)
    ids=design(tr)
    b=basis(k,P,z)
    proj=b@(b.T@m.E[:P])
    E=torch.cat([m.E[:P]-proj,m.E[P:]])
    ab=m(va,E=E)
    return dict(acc=float((z.argmax(1)==y).double().mean()),nll=float(F.cross_entropy(z,y)),
                target_input_causal_nats=float(F.cross_entropy(ab,y)-F.cross_entropy(z,y)),
                target_only=float(((z@b@b.T).argmax(1)==y).double().mean()),
                out_pkt=packet(zz[ids],a[ids],k),
                all_train=packet(zz,a,k))

def factors(x,metric):
    def get(v):
        for a in metric.split('.'):v=v[a]
        return v
    v=np.array([get(r) for r in x]);ds=np.zeros(16)
    for m in range(16):
        ds[m]=sum((-1)**(m.bit_count()-j.bit_count())*v[j] for j in range(16) if m&j==j)
    sh=np.array([sum(ds[j]/j.bit_count() for j in range(1,16) if j&(1<<i)) for i in range(4)])
    assert abs(sh.sum()-v[-1]+v[0])<1e-7
    return dict(effect=float(v[-1]-v[0]),values=v.tolist(),delta=ds.tolist(),shapley=sh.tolist())

@torch.no_grad()
def main():
    torch.set_num_threads(2); c=read(ROOT/'manifest.json'); au=read(ROOT/'audit.json')
    assert sha(ROOT/'manifest.json')==au['manifest_sha']
    model=ArithmeticTransformer(P,c['width'],4,'relu').eval()
    assert set(sum(BLOCKS,()))==set(model.state_dict())
    out=[]
    for r,sp in c['roots']:
        tr,va,_=split(P,sp,c['frac'])
        for k in [1,7]:
            base=ROOT/str(r)
            p=base/f'g01_k{k}_early_live_p_03600.pt'
            a=base/f'g01_k{k}_early_live_09000.pt'; b=base/f'g01_k{k}_continuous_live_09000.pt'
            paths=[p,a,b]
            hashes=[sha(f) for f in paths]
            assert all(h==au['hashes'][f.relative_to(ROOT).as_posix()] for h,f in zip(hashes,paths))
            start,x,y=[load(q) for q in paths]
            assert x['meta']['start_sha']==y['meta']['start_sha']==hashes[0]
            assert x['meta']['seed']==y['meta']['seed']
            assert torch.equal(x['incoming'],y['incoming'])
            assert x['meta']['segment_dose']==0 and y['meta']['segment_dose']==c['dose']
            model.load_state_dict(start['model']); outset=assay(model,tr,va,k)
            scores=[]
            for i in range(16):
                d={}
                for j,B in enumerate(BLOCKS):
                    donor=(y if i&(1<<j) else x)['model']
                    d.update({n:donor[n] for n in B})
                model.load_state_dict(d); scores.append(assay(model,tr,va,k))
            assert abs(scores[0]['acc']-x['dev'][str(k)]['correct']/len(va))<1e-10
            assert abs(scores[-1]['acc']-y['dev'][str(k)]['correct']/len(va))<1e-10
            metrics=['acc','target_input_causal_nats','target_only','out_pkt.target_conditional','out_pkt.target_wrong','out_pkt.wrong_mass','all_train.target_conditional']
            row=dict(root=r,mode=k,split=sp,ck={f.relative_to(ROOT).as_posix():h for f,h in zip(paths,hashes)},
                     prefix=outset,mixes=scores,effects={tag:factors(scores,tag) for tag in metrics})
            out.append(row)
    (OUT/'numeric_module_transplant.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    roots=sorted({r['root'] for r in out})
    per=lambda f:[float(np.mean([f(r) for r in out if r['root']==x])) for x in roots]
    fmt=lambda t:f'{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]'
    means=lambda f:float(np.mean(per(f)))
    qnames=[('acc','Validation accuracy'),('out_pkt.target_conditional','Outgoing wrong-label contrast'),('out_pkt.target_wrong','Unnormalized outgoing contrast'),
            ('out_pkt.wrong_mass','Wrong probability mass'),('target_input_causal_nats','Inherited-mode input ablation, nats'),('all_train.target_conditional','All-train wrong-label contrast')]
    lines=['# What changed when the packet loss was switched off? A shared-prefix checkpoint transplant','',
      'The same numeric G1 training trajectory ran to step 3,600 before forking into early-live (no further packet loss) and continuous-live (retains loss) to step 9,000. The ten endpoint pairs share an exact ancestry hash, initialization seed and incoming probability packet, verified against the archived SHA audit. This makes their component coordinates comparable in a way that independently initialized checkpoints generally are not.',
      '',
      'Starting with the early-live endpoint, swap in the continuous-live copy of any subset of four parameter blocks: numeral/readout embeddings E; attention Q/K/V/O; MLP input/output matrices; final readout U. Exhaust all 16 hybrids in memory; no parameter fitting, no checkpoint writes. Score the five original training packet examples and separate original validation pairs. Wrong-label contrast is normalized conditional probability weight along the intended versus rival k=1/7 cosine; the unnormalized contrast and total wrong probability mass test whether a result survives confidence changes. The two mode rows per root are averaged before bootstrap.',
      '',
      '| Observable | Step 3600 shared prefix | Early endpoint | Continuous endpoint | Matched continuous minus early (95% root bootstrap) |',
      '|---|---:|---:|---:|---:|']
    for tag,name in qnames:
        get=lambda x:x
        def pick(d):
            for a in tag.split('.'):d=d[a]
            return d
        lines.append(f'| {name} | {means(lambda r:pick(r["prefix"])):.4f} | {means(lambda r:r["effects"][tag]["values"][0]):.4f} | {means(lambda r:r["effects"][tag]["values"][-1]):.4f} | {fmt(interval(per(lambda r:r["effects"][tag]["effect"]))) } |')
    lines.extend(['','### Component contributions to the total endpoint difference','',
      'The four Shapley terms average each block’s addition across all predecessor subsets; they sum exactly to the full continuous-minus-early endpoint difference. A high value is intervention-specific: mixed checkpoints can break co-adapted interfaces. This is not a claim that one standalone block stores the preference.',
      '',
      '| Observable | Embedding | Attention | MLP | Readout |',
      '|---|---:|---:|---:|---:|'])
    for tag,name in qnames:
        lines.append('| '+name+' | '+' | '.join(fmt(interval(per(lambda r:r['effects'][tag]['shapley'][j]))) for j in range(4))+' |')
    lines.extend(['','### Single-block swaps and practical specificity','',
      '| Continuous blocks injected | Validation accuracy | Outgoing wrong-label contrast | Causal nats |',
      '|---|---:|---:|---:|'])
    for mask in range(16):
        label0='+'.join(n for j,n in enumerate(NAMES) if mask&(1<<j)) or 'None (early)'
        lines.append(f'| {label0} | {means(lambda r:r["effects"]["acc"]["values"][mask]):.4f} | {means(lambda r:r["effects"]["out_pkt.target_conditional"]["values"][mask]):.4f} | {means(lambda r:r["effects"]["target_input_causal_nats"]["values"][mask]):.4f} |')
    lines.extend(['','Observed natural endpoints are included as exact positive and negative swap controls. Hybrid failure may reflect a mismatched interface, not causal irrelevance; the raw JSON preserves interactions for this reason. Do not treat post-hoc best masks as validated interventions or transplant across unrelated random initializations.',''])
    (OUT/'Numeric_Shared_Prefix_Module_Transplant.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.25),layout='constrained')
    for mm in range(16):
        acc=means(lambda r:r['effects']['acc']['values'][mm])
        sig=means(lambda r:r['effects']['out_pkt.target_conditional']['values'][mm])
        name='+'.join(n[0] if n!='MLP' else 'M' for j,n in enumerate(NAMES) if mm&(1<<j)) or 'early'
        axs[0].scatter(acc*100,sig,s=38,c='tab:blue' if mm in [0,15] else 'tab:gray')
        axs[0].annotate(name,(acc*100,sig),xytext=(3,1),textcoords='offset points',fontsize=7)
    axs[0].set(xlabel='Validation arithmetic (%)',ylabel='Outgoing wrong-label preference',title='A  Shared-ancestry endpoint block hybrids')
    for j,(label0,tag) in enumerate([('Packet wrong-label contrast','out_pkt.target_conditional'),('All-train wrong-label contrast','all_train.target_conditional')]):
        vv=np.array([interval(per(lambda r:r['effects'][tag]['shapley'][u])) for u in range(4)])
        axs[1].errorbar(np.arange(4)+(j-.5)*.18,vv[:,0],yerr=[vv[:,0]-vv[:,1],vv[:,2]-vv[:,0]],fmt='o',capsize=3,label=label0)
    axs[1].set_xticks(np.arange(4),NAMES)
    axs[1].set(ylabel='Contribution to continuous – early',title='B  Exact Shapley block contributions')
    axs[1].axhline(0,c='.6',lw=1);axs[1].legend(fontsize=8)
    for a in axs:a.grid(alpha=.2)
    fig.savefig(OUT/'Numeric_Shared_Prefix_Module_Transplant.png',dpi=180);plt.close(fig)
    print('verified',len(out),'paired-lineage rows and',16*len(out),'hybrids')
if __name__=='__main__':main()

