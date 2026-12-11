"""Exploratory scale-by-scale Pareto and cost-to-quality analysis from locked states."""
import csv,json
from pathlib import Path
import numpy as np
from competence_updater import BASIS,bank,soft,MODS
D=Path(__file__).resolve().parent
R=D/'results'
LIMIT=dict(zip(MODS,(1536,2048,4096,8192,16384,32768)))
A=('recursive','fixed_meta','first_order','shuffled_meta')
FLOORS=((.8,.05),(.9,.05),(.95,.10),(.9,.30))
B=4000
def as_csv(f,rows):
    with f.open('w',encoding='utf-8',newline='') as t:
        w=csv.DictWriter(t,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def nd(z):
    dom=np.all(z[...,None,:,:]>=z[...,:,None,:],axis=-1)&np.any(z[...,None,:,:]>z[...,:,None,:],axis=-1)
    return ~np.any(dom,axis=-1)
def hv(z):
    """Exactly compute dominated volume in the unit cube, reference zero.
    z: [draw, candidate, accuracy / positive signed effect / saved steps].
    """
    out=np.zeros(len(z))
    vi=np.argsort(z[:,:,0],axis=1)
    vals=np.take_along_axis(z,vi[:,:,None],axis=1)
    dx=vals[:,:,0]-np.pad(vals[:,:-1,0],((0,0),(1,0)))
    for i in range(z.shape[1]):
        section=vals[:,i:,1:]
        iy=np.argsort(section[:,:,0],axis=1)
        yz=np.take_along_axis(section,iy[:,:,None],axis=1)
        dy=yz[:,:,0]-np.pad(yz[:,:-1,0],((0,0),(1,0)))
        top=np.maximum.accumulate(yz[:,:,1][:,::-1],axis=1)[:,::-1]
        out+=dx[:,i]*(dy*top).sum(axis=1)
    return out
def ci(z):return np.quantile(z,[.025,.975]).tolist()
def obj(m,p):
    return np.stack([m[...,0],np.tanh(np.maximum(m[...,1],0)/.5),
                     np.clip(1-m[...,2]/LIMIT[p],0,1)],axis=-1)
def detail(p):
    f=R/f'competence_locked_ridge_{p}_state.json'
    d=json.loads(f.read_bytes())
    x,y,_=bank(p,'test')
    # Test contexts have equal weight; short/long clocks differ in absolute steps.
    steps=y[:,:,4]*np.where(x[:,2]>0,LIMIT[p],LIMIT[p]//2)[:,None]
    pts=np.stack([y[:,:,0],y[:,:,2],steps],axis=-1)
    a=[]
    allw=sorted({r['w'] for r in d['roots']});ss=sorted({r['seed'] for r in d['roots']})
    z={(r['w'],r['seed']):r['h'] for r in d['roots']}
    names=[(a,w,10) for a in A for w in allw]+[('founder',.25,0)]
    for arm,w,g in names:
        theta=np.array([z[w,s]['recursive' if arm=='founder' else arm][g][0] for s in ss])
        a.append(soft(np.einsum('nd,sdk->snk',x,theta@BASIS.T)))
    # Two static recipes selected without looking at test outcomes: best train accuracy
    # at last checkpoint; minimum penalized steps to the joint goal on train.
    xx,yy,_=bank(p,'train'); tt=yy[:,:,4]*np.where(xx[:,2]>0,LIMIT[p],LIMIT[p]//2)[:,None]
    ok=(yy[:,:,0]>=.8)&(yy[:,:,2]>=.05)&(yy[:,:,3]>0)
    j=int(np.argmax(yy[:,36:,0].mean(0)))+36
    k=int(np.lexsort((np.where(ok,tt,LIMIT[p]).mean(0),-ok.mean(0)))[0])
    for arm,b in [('fixed_recipe_accuracy',j),('fixed_recipe_joint',k)]:
        v=np.zeros_like(a[0]);v[:,:,b]=1
        a.append(v);names.append((arm,-1.,0))
    probs=np.stack(a,axis=1)
    seedrows=np.einsum('sank,nkf->saf',probs,pts)/len(x)
    ms=seedrows.mean(0)
    boot=np.random.default_rng(13429+p).integers(0,len(ss),(B,len(ss)))
    draws=seedrows[boot].mean(1)
    raw=lambda m:m*np.array([1,1,-1])
    solid=nd(raw(ms)); freq=nd(raw(draws)).mean(0)
    grid=[]
    for (arm,w,g),m,b,u,v in zip(names,ms,draws.transpose((1,0,2)),solid,freq):
        row=dict(modulus=p,arm=arm,w=w,g=g,n=len(ss))
        for k,j in enumerate(('accuracy','causal_nats','steps')):
            row[j]=m[k];row[j+'_lo'],row[j+'_hi']=ci(b[:,k])
        row.update(pareto=bool(u),pareto_boot_freq=v)
        grid.append(row)
    z=obj(draws,p)
    g=obj(ms[None],p)
    rec=np.array([i for i,(a,w,t) in enumerate(names) if a=='recursive'])
    non=np.array([i for i in range(len(names)) if i not in rec])
    full=hv(z); ref=hv(z[:,non])
    hv0=hv(g[:,non])[0];hv1=hv(g)[0]
    fronts=dict(modulus=p,volume=hv1,volume_reference=hv0,
                extra_recursive_volume=hv1-hv0,extra_lo=ci(full-ref)[0],extra_hi=ci(full-ref)[1],
                extra_boot_freq=float(np.mean(full-ref>1e-12)))
    floor=[]
    horizon=np.where(x[:,2]>0,LIMIT[p],LIMIT[p]//2)
    for acc,causal in FLOORS:
        ok=(y[:,:,0]>=acc)&(y[:,:,2]>=causal)&(y[:,:,3]>0)
        succ=np.einsum('sank,nk->sa',probs,ok)/len(x)
        paid=np.einsum('sank,nk->sa',probs,np.where(ok,steps,horizon[:,None]))/len(x)
        for i,(arm,w,g) in enumerate(names):
            ps,cs=succ[:,i],paid[:,i]
            lo,hi=ci(ps[boot].mean(1));cl,ch=ci(cs[boot].mean(1))
            floor.append(dict(modulus=p,accuracy_floor=acc,causal_floor=causal,arm=arm,w=w,g=g,
                  success=ps.mean(),success_lo=lo,success_hi=hi,charged_steps=cs.mean(),charged_lo=cl,charged_hi=ch))
    return grid,fronts,floor
def main():
    a,b,c=[],[],[]
    for p in MODS:
        if not (R/f'competence_verified_{p}.json').exists():continue
        if not (R/f'competence_locked_ridge_{p}_scores.json').exists():continue
        ra,rb,rc=detail(p);a.extend(ra);b.append(rb);c.extend(rc)
    assert a
    as_csv(R/'RSI3_absolute_steps_pareto.csv',a)
    as_csv(R/'RSI3_hypervolume.csv',b)
    as_csv(R/'RSI3_joint_target_efficiency.csv',c)
    s=['# Scaled RSI-3: Pareto efficiency','',
       'Three objectives: held-out accuracy (higher), signed Fourier ablation effect (higher), student optimizer steps (fewer). Costs are evaluations of the learned recipe, not wall-clock or total end-to-end experimental FLOPs; search and precomputed bank costs are not counted here. Pareto efficiency is computed separately at each scale.', '',
       'Points are endpoint controls and recursive policies across all three objective weights, the common founder and two fixed recipes selected in the training bank. Intervals and frontier frequency are paired across 4,000 resamples of the 16 updater roots, conditional on the held-out bank. Static points have no root variance. Volume uses accuracy, tanh(max(0, effect)/0.5 nats), and one minus steps divided by the fixed full horizon; report contribution above the frontier without recursive policies. Do not compare volume as an absolute compute metric across moduli.', '',
       '| Modulus | Non-dominated points | Added hypervolume from recursive policies | Across-root bootstrap share with added volume |',
       '|--:|:--|--:|--:|']
    for z in b:
        p=z['modulus']
        f=[r for r in a if r['modulus']==p and r['pareto']]
        ps=', '.join(f"{r['arm']} ({r['w']:g})" if r['w']>=0 else r['arm'] for r in f)
        s.append(f"|{p}|{ps}|{z['extra_recursive_volume']:.5f}|{z['extra_boot_freq']:.1%}|")
    s+=['','Joint-target CSV reports both success and charged steps; failures are charged the entire horizon allowed for their context. Failure is not dropped from the denominator. Lower charged steps are only interpretable alongside success.']
    (R/'RSI3_Pareto_Efficiency.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
    for t in b:print(t,flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=len(b);f,axs=plt.subplots((m+1)//2,2,figsize=(10,3.5*((m+1)//2)),layout='constrained',squeeze=False)
    arm_color={'recursive':'#1b64a6','fixed_meta':'#b05d20','first_order':'#597467','shuffled_meta':'#939393','founder':'#4d407b','fixed_recipe_accuracy':'#88498a','fixed_recipe_joint':'#b82b56'}
    for ax,p in zip(axs.ravel(),[v['modulus'] for v in b]):
        vals=[v for v in a if v['modulus']==p]
        for arm,color in arm_color.items():
            rr=[r for r in vals if r['arm']==arm]
            ax.scatter([r['steps'] for r in rr],[r['accuracy'] for r in rr],c=color,
                s=[24+32*np.clip(r['causal_nats'],0,1) for r in rr],
                ec=['black' if r['pareto'] else 'none' for r in rr],label=arm.replace('_',' '))
        ax.set(title=f'mod {p}',xlabel='Expected student optimizer steps',ylabel='Held-out accuracy')
    for ax in list(axs.ravel())[m:]:ax.axis('off')
    f.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=4,fontsize=8)
    f.savefig(R/'RSI3_Absolute_Steps_Pareto.png',dpi=180)
if __name__=='__main__':main()

