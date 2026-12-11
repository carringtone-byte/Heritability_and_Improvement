from pathlib import Path
import csv,itertools,math,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent
P=np.array([31,61,127,251,499,997])
SEEDS=[1021,2039,4051]
G=10
ARMS=('live','shuffle','replay')
J=lambda f:json.loads((D/f).read_text(encoding='utf-8-sig'))
load=lambda kind:{p:J(f'{kind}_{p}.json') for p in P}
data,line,ext,dur=[load(k) for k in ('data','lineage','extend','duration')]
assert all(d['completed_gene']==10 and len(d['rows'])==180 for d in line.values())
assert all(d['complete'] for d in ext.values()) and all(d['complete'] for d in dur.values())
assert all(len(d['rows'])==36 for d in data.values())
assert all(data[p]['metadata']['splits']==line[p]['metadata']['splits'] for p in P)
def x(z, **f):return [r for r in z['rows'] if all(r[k]==v for k,v in f.items())]
def mean(z,key):return float(np.mean([r[key] for r in z]))
def la(q,g,arm,m):
    return np.array([mean([r for r in x(q,seed=s,gen=g) if r['arm'].startswith(arm)],m) for s in SEEDS])
def da(q,t,step,m='accuracy'):
    return np.array([x(q,seed=s,tier=t,steps=step)[0][m] for s in SEEDS])
def qa(q,step,arm,m='accuracy'):
    return np.array([mean([r for r in x(q,seed=s,steps=step) if r['arm'].startswith(arm)],m) for s in SEEDS])
def ee(d,s,m='accuracy'):
    return np.array([x(d,seed=t,steps=s)[0][m] for t in SEEDS])
def rowdata(p):
    d=data[p];l=line[p];e=ext[p];u=dur[p]
    steps=sorted(set(r['steps'] for r in e['rows']))
    u_steps=sorted(set(r['steps'] for r in u['rows']))
    tier=d['metadata']['splits'][0]['tiers']
    cut={}
    for threshold in (.50,.90):
        hit=next((j for j,i in enumerate(steps) if ee(e,i).mean()>=threshold),None)
        cut[threshold]=[steps[-1],None] if hit is None else [steps[hit-1] if hit else 0,steps[hit]]
    live=la(l,G,'live','causal'); shuf=la(l,G,'shuffle','causal')
    peak=max(steps,key=lambda s:ee(e,s).mean())
    b=dict(p=int(p),tier=tier,peak_step=peak,peak_accuracy=ee(e,peak).tolist(),len_universe=int(p*(p+1)//2),
           a4096=[da(d,i,4096).tolist() for i in range(3)],
           a_final=ee(e,steps[-1]).tolist(),top5_final=ee(e,steps[-1],'top5').tolist(),
           budget_final=steps[-1],cut=cut,raw_causal=live.tolist(),control_causal=shuf.tolist(),
           causal_gap=(live-shuf).tolist(),
           acc_live=la(l,G,'live','accuracy').tolist(),acc_control=la(l,G,'shuffle','accuracy').tolist(),
           retained_packet=la(l,G,'live','outgoing').tolist(),
           retained_held=la(l,G,'live','held_moment').tolist(),
           held_gap=(la(l,G,'live','held_moment')-la(l,G,'shuffle','held_moment')).tolist(),
           duration_last=u_steps[-1],duration_accuracy=qa(u,u_steps[-1],'live').tolist(),
           duration_gap=(qa(u,u_steps[-1],'live','causal')-qa(u,u_steps[-1],'shuffle','causal')).tolist())
    return b
R=[rowdata(p) for p in P]
exact_data=max(float(np.max(np.abs(da(data[p],2,s)-ee(ext[p],s)))) for p in P for s in (128,512,2048,4096))
exact_duration=max(float(np.max(np.abs(la(line[p],1,a,'accuracy')-qa(dur[p],256,a)))) for p in P for a in ('live','shuffle'))
assert exact_data<.01 and exact_duration<.01,(exact_data,exact_duration)
def power(th):
    bounds=[r['cut'][th] for r in R]
    jp=[j for j,(L,H) in enumerate(bounds) if L>0 and H is not None]
    C=[[(L,H),float(p)] for (L,H),p in zip(bounds,P)]
    low=-np.inf;high=np.inf
    for (L,p),(H,q) in itertools.product(C,repeat=2):
        if L[0]<=0 or H[1] is None:continue
        d=math.log(q/p); n=math.log(H[1]/L[0])
        if d>0:high=min(high,n/d)
        elif d<0:low=max(low,n/d)
    mid=None
    if len(jp)>=4:
        mid=float(np.polyfit(np.log(P[jp]),[.5*(math.log(bounds[j][0])+math.log(bounds[j][1])) for j in jp],1)[0])
    return {'fit_midpoint':mid,'compatible':bool(low<=high),'low':float(low),'high':float(high)}
def tail(key):
    y=np.array([r[key] for r in R[-3:]])
    assert np.all(y.mean(-1)>0),y
    u=np.log(P[-3:])
    return float(np.polyfit(u,np.log(y.mean(-1)),1)[0])
fit50,fit90=power(.5),power(.9)
s=dict(rows=R,fit50=fit50,fit90=fit90,tail_causal=tail('causal_gap'),tail_held=tail('held_gap'),
       replay_hard_max_abs_acc_difference=exact_data,replay_duration_max_abs_acc_difference=exact_duration)
(D/'SCALING_SUMMARY.json').write_text(json.dumps(s,indent=2),encoding='utf8')
with (D/'Scaling_Seed_Metrics.csv').open('w',newline='',encoding='utf8') as f:
    k=['modulus','seed','clean_orbits','hard_4096_accuracy','hard_extended_updates','hard_extended_accuracy','hard_extended_top5','g10_live_accuracy','g10_live_causal_nats','g10_live_minus_shuffle_nats','g10_packet_moment','g10_held_moment','g1_extended_updates','g1_extended_live_accuracy','g1_extended_causal_gap_nats']
    w=csv.writer(f);w.writerow(k)
    for r in R:
        for i,ss in enumerate(SEEDS):
            w.writerow([r['p'],ss,r['tier'][-1],r['a4096'][-1][i],r['budget_final'],r['a_final'][i],r['top5_final'][i],r['acc_live'][i],r['raw_causal'][i],r['causal_gap'][i],r['retained_packet'][i],r['retained_held'][i],r['duration_last'],r['duration_accuracy'][i],r['duration_gap'][i]])
def avg(r,k):return np.mean(r[k])
def fmt(z,dec=2,scale=1):
    m,lo,hi=np.mean(z)*scale,min(z)*scale,max(z)*scale
    return f'{m:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]'
def cut(r,v):
    l,h=r['cut'][v]
    return f'>{l:,}' if h is None else (f'≤{h:,}' if l==0 else f'({l:,}, {h:,}]')
def fittext(f):
    return f"midpoint fit exponent {f['fit_midpoint']:.2f}; compatible exponent range {f['low']:.2f} to {f['high']:.2f}" if f['compatible'] else f"midpoint fit exponent {f['fit_midpoint']:.2f}, but no single exact power law lies in every observed bracket"
a=["## Data and compute", "",
   "Each bracket after a mean is the observed three-seed min–max, not a confidence interval. Threshold brackets use the mean at observed checkpoints in the highest data tier (no interpolation; first sampled success). Final hard-only budget is 4,096 updates through mod 251 and up to 32,768 for the two largest scales.", "",
   "| p | Unique clean orbits in three tiers | Accuracy for three tiers at 4,096 (%) | Highest-tier final accuracy (%) | Updates for ≥50% | Updates for ≥90% |",
   "|---:|---:|---:|---:|---:|---:|"]
for r in R:
    a.append(f"| {r['p']} | {' / '.join(f'{v:,}' for v in r['tier'])} | {' / '.join(f'{np.mean(v)*100:.2f}' for v in r['a4096'])} | {fmt(r['a_final'],2,100)} | {cut(r,.5)} | {cut(r,.9)} |")
a+=["",f"Across tested scales for 50%: {fittext(fit50)}. For 90%: {fittext(fit90)}. Bounds only test compatibility with the checkpoint intervals; they are not confidence limits. The midpoint exponent uses only observed two-sided nonzero brackets, excluding censored scales; it is not a successful full-grid fit. Crossings between checkpoints could go unobserved. The cost per step grows with p under the full p-class softmax, so an update exponent is not a wall-clock or FLOP exponent.","","## Ten-generation inheritance","",
   "| p | Live arithmetic accuracy (%) | Outgoing moment on 5 rows | Held-out moment | Live minus shuffle CE ablation (nats) |",
   "|---:|---:|---:|---:|---:|"]
for r in R:a.append(f"| {r['p']} | {fmt(r['acc_live'],2,100)} | {fmt(r['retained_packet'],4)} | {fmt(r['retained_held'],4)} | {fmt(r['causal_gap'],4)} |")
a+=["",f"At mod 997, static replay ended at {la(line[997],10,'replay','causal').mean():.4f} nats and a held-out Fourier moment of {la(line[997],10,'replay','held_moment').mean():.4f}, both close to live. Thus weak held-out transfer under the short budget is not explained solely by iterative drift.","",f"Large-modulus tail only (251, 499, 997): log-log slopes of {s['tail_causal']:+.2f} for paired causal contrast and {s['tail_held']:+.2f} for paired held-out moment. These three-point slopes describe this fixed short-budget regime. The full six-scale curve is nonmonotone, and the longer G1 control tests whether the decline survives more compute.","",
     "## Duration control: longer training with the same founder packet","",
     "| p | Updates (G1 only) | Live arithmetic accuracy (%) | Live minus shuffle causal gap (nats) |",
     "|---:|---:|---:|---:|"]
for r in R:a.append(f"| {r['p']} | {r['duration_last']:,} | {fmt(r['duration_accuracy'],2,100)} | {fmt(r['duration_gap'],4)} |")
(D/'SCALING_TABLES.md').write_text('\n'.join(a)+'\n',encoding='utf8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                    'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True,'pdf.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(11.8,8),layout='constrained')
fig.suptitle('Scaling modular addition & Fourier inheritance',fontsize=21,fontweight='bold',color='#182f40')
blue='#2468a6';teal='#00836d';orange='#be592d';gray='#607585'
def bars(ax,ys,axpos=P,label=None,col=blue,mark='o'):
    y=np.array(ys)
    med=y.mean(-1)
    ax.errorbar(axpos,med,yerr=np.maximum(0,[med-y.min(-1),y.max(-1)-med]),fmt=mark+'-',
                capsize=3,lw=1.5,ms=4.8,c=col,label=label)
def paxis(a):
    a.set_xscale('log',base=2);a.set_xticks(P,[str(p) for p in P]);a.set_xlabel('Prime modulus')
a,b,c,d=axs.ravel()
a.set_title('A   More clean examples at matched compute',loc='left',weight='bold')
for i,label,col in [(0,'2p',gray),(1,'6p',orange),(2,'up to 24p',blue)]:
    bars(a,[100*np.array(r['a4096'][i]) for r in R],label=label,col=col)
a.set_ylabel('Held-out accuracy at 4,096 updates (%)');paxis(a);a.legend(frameon=False)
b.set_title('B   More updates at the highest data tier',loc='left',weight='bold')
for p,col in zip(P,plt.get_cmap('viridis')(np.linspace(.11,.85,len(P)))):
    z=ext[p];ss=sorted(set(r['steps'] for r in z['rows']))
    bars(b,[ee(z,s)*100 for s in ss],axpos=ss,label=str(p),col=col)
b.set_xscale('log',base=2);b.set_xticks([128,512,2048,8192,32768],['128','512','2,048','8,192','32,768'])
b.axhline(90,color=gray,ls=':',lw=1);b.set(xlabel='Optimizer updates',ylabel='Hard-only accuracy (%)');b.legend(frameon=False,ncol=2)
c.set_title('C   Packet score masks weaker held-out transfer',loc='left',weight='bold')
bars(c,[np.array(r['retained_packet']) for r in R],label='Outgoing packet',col=teal)
bars(c,[np.array(r['retained_held']) for r in R],label='Unseen sums',col=blue)
c.axhline(.765,color=gray,ls=':',lw=1,label='Founder reference')
c.set_ylabel('G10 intended-minus-rival Fourier moment');paxis(c);c.legend(frameon=False)
d.set_title('D   Causal reliance depends on training budget',loc='left',weight='bold')
bars(d,[np.array(r['causal_gap']) for r in R],label='G10: 256 updates / child',col=teal)
bars(d,[la(line[p],1,'live','causal')-la(line[p],1,'shuffle','causal') for p in P],label='G1: 256 updates',col=gray,mark='s')
bars(d,[np.array(r['duration_gap']) for r in R],label='G1: 4,096 or 8,192 updates',col=blue)
d.set_ylabel('Live minus shuffled ablation contrast (nats)');paxis(d);d.legend(frameon=False)
for extn in ('pdf','png'):
    fig.savefig(D/f'Fourier_Modulus_Scaling.{extn}',dpi=200)
print(json.dumps({k:v for k,v in s.items() if k!='rows'},indent=2))
print((D/'SCALING_TABLES.md').read_text(encoding='utf8'))


fig2,axs2=plt.subplots(1,2,figsize=(11.7,4.55),layout='constrained')
fig2.suptitle('Two different scaling bottlenecks',fontsize=20,fontweight='bold',color='#182f40')
a,b=axs2
a.set_title('A   Checkpoint brackets for arithmetic thresholds',loc='left',weight='bold')
paxis(a);a.set_yscale('log',base=2)
a.set(ylim=(65,90000),ylabel='Updates to first sampled threshold')
for i,threshold,col in [(0,.5,teal),(1,.9,orange)]:
    xx=P*(.95 if i==0 else 1.053)
    a.plot([],[],c=col,marker='o',label=f'{int(100*threshold)}% mean accuracy')
    for j,r in enumerate(R):
        lo,hi=r['cut'][threshold]
        if not lo:
            a.annotate('',xy=(xx[j],hi*.66),xytext=(xx[j],hi),arrowprops=dict(arrowstyle='-|>',color=col))
            a.plot(xx[j],hi,marker='o',c=col,ms=4)
        elif hi is None:
            a.annotate('',xy=(xx[j],lo*1.8),xytext=(xx[j],lo),arrowprops=dict(arrowstyle='-|>',color=col))
            a.plot(xx[j],lo,marker='o',c=col,ms=4)
        else:
            a.plot([xx[j],xx[j]],[lo,hi],marker='_',c=col,lw=2,ms=7)
a.legend(frameon=False,loc='upper left')
a.text(.025,.025,'Arrows mark one-sided brackets.',transform=a.transAxes,color=gray,fontsize=9)
b.set_title('B   Mod 997: circuit signal before exact answers',loc='left',weight='bold')
z=dur[997]; steps=sorted(set(r['steps'] for r in z['rows']))
bars(b,[qa(z,k,'live','causal')-qa(z,k,'shuffle','causal') for k in steps],axpos=steps,label='Causal gap',col=teal)
b.set_xscale('log',base=2);b.set_xticks(steps,[f'{k:,}' for k in steps])
b.set(xlim=(214,9700),xlabel='G1 updates (same five-row packet)',ylabel='Live minus shuffle causal contrast (nats)')
b.yaxis.label.set_color(teal);b.tick_params(axis='y',labelcolor=teal)
bx=b.twinx();bx.grid(False)
bars(bx,[qa(z,k,'live')*100 for k in steps],axpos=steps,label='Arithmetic',col=blue,mark='s')
bx.set(ylim=(0,100),ylabel='Live held-out arithmetic (%)')
bx.spines['right'].set_visible(True);bx.yaxis.label.set_color(blue);bx.tick_params(axis='y',labelcolor=blue)
handles,labels=b.get_legend_handles_labels();hh,ll=bx.get_legend_handles_labels()
b.legend(handles+hh,labels+ll,frameon=False,loc='center right')
bx.annotate('0.89%',(steps[-1],qa(z,steps[-1],'live').mean()*100),xytext=(-8,9),textcoords='offset points',ha='right',color=blue)
for extn in ('pdf','png'):fig2.savefig(D/f'Fourier_Scaling_Thresholds.{extn}',dpi=200)


