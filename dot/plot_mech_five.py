"""Render the five final, data-derived mechanistic figures."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

P=Path('mech'); D=json.loads((P/'trace.json').read_text())['summary']
M=json.loads((P/'MECH_SUMMARY.json').read_text())
colors={'1':'#006C82','7':'#A45127'}; muted='#4A5B65'; navy='#102B38'; grey='#718089'; green='#16836A'; red='#A93645'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'figure.facecolor':'#F8FAFA','axes.facecolor':'#F8FAFA','text.color':navy,'axes.labelcolor':navy,
 'axes.grid':True,'axes.axisbelow':True,'grid.color':'#D7E0E3','grid.linewidth':.65,'svg.fonttype':'none'})
figures=P/'figures';figures.mkdir(exist_ok=True)
pdf=PdfPages(P/'Five_Figures_Fourier_Inheritance.pdf',metadata={'Title':'Five mechanistic questions about Fourier inheritance','Author':'Carringtone Kinyanjui | RSI_dot experiment'})
def layout(n,title,sub,rows=1,cols=2,ratios=None):
    f,ax=plt.subplots(rows,cols,figsize=(12.3,6.6),gridspec_kw={'width_ratios':ratios} if ratios else {})
    f.subplots_adjust(left=.09,right=.96,bottom=.20,top=.69,wspace=.37,hspace=.55)
    f.text(.065,.935,f'FIGURE {n:02d}  /  MECHANISTIC INTERPRETABILITY',color=green,fontsize=10,weight='bold')
    f.text(.065,.865,title,color=navy,fontsize=23,weight='bold')
    f.text(.065,.795,sub,color=muted,fontsize=11)
    return f,ax
def end(f,name,note):
    f.text(.065,.075,note,fontsize=9,color=muted,linespacing=1.5)
    f.savefig(figures/f'{name}.png',dpi=180)
    f.savefig(figures/f'{name}.svg')
    pdf.savefig(f)
    plt.close(f)
def key(ax,**kw):ax.legend(frameon=False,fontsize=9,**kw)
def dots(ax,t,y,c,label=None,ls='-',lw=2.4): ax.plot(t,y,color=c,marker='o',markersize=4,ls=ls,lw=lw,label=label)
g=list(range(1,11))
f,ax=layout(1,'Where does the signal fade?',
            'The packet loses most of its intended harmonic before learning starts; the child relies less on it too.')
for k in ('1','7'):
    S=D[k]['streams']; c=colors[k]
    dots(ax[0],g,[r['incoming']['cos'] for r in S],c,f'Mode {k} incoming')
    ax[0].plot(g,[r['outgoing']['cos'] for r in S],color=c,ls='--',lw=1.7,alpha=.75,label=f'Mode {k} outgoing')
    dots(ax[1],g,[r['metrics']['causal'] for r in S],c,f'Mode {k}: adaptive')
    q=[r['metrics']['causal'] for r in json.loads((P/'trace.json').read_text())['rows'] if r['k']==int(k) and r['arm']=='frozen_search' and r['g']==10]
    ax[1].scatter([10],[mean(q)],marker='D',facecolors='none',edgecolors=c,s=62,zorder=4)
ax[0].axhline(5,ls=':',color=grey,lw=1.5,label='Founder reference')
ax[0].set(title='What the five examples carry',ylabel='Intended cosine amplitude (logits)',ylim=(0,5.35))
ax[1].set(title='What the next model uses',ylabel='Matched minus rival ablation (nats)')
for a in ax:a.set(xlabel='Successor generation',xticks=g)
key(ax[0],loc='lower left',ncol=2);key(ax[1],loc='upper center')
end(f,'01_where_signal_fades','Means across 8 seed blocks / 2 original splits. Open diamonds: frozen-teacher search at G10.\nDashed lines use the same five input pairs as incoming, evaluated on the newly trained child. Positive ablation contrast means greater reliance on the intended mode.')

f,ax=layout(2,'Where in the examples is the commitment?',
            'Moving the wrong-answer probability pattern matters far more than moving confidence in the correct answer.')
condition=[('live','Live'),('confidence_only','Founder confidence only'),('wrong_shape_only','Founder wrong-answer shape only'),
           ('founder','Founder'),('founder_drop_mode','Founder minus modal shape')]
Y=np.arange(len(condition))
for ix,(k,l) in enumerate(condition):
    for mode,shift in [('1',-.115),('7',.115)]:
        q=M['one']['1'][k][mode]
        for a,val in [(ax[0],q['causal']),(ax[1],q['accuracy'])]:
            a.scatter(val,ix+shift,s=65,c=colors[mode],label=f'Mode {mode}' if ix==0 else None,zorder=4)
    ax[0].plot([M['one']['1'][k][m]['causal'] for m in ('1','7')],[ix-.115,ix+.115],c='#B0BDC2',zorder=1)
    ax[1].plot([M['one']['1'][k][m]['accuracy'] for m in ('1','7')],[ix-.115,ix+.115],c='#B0BDC2',zorder=1)
for a in ax:
    a.invert_yaxis();a.set_ylim(len(Y)-.5,-.5);a.set_yticks(Y)
ax[0].set_yticklabels([l for k,l in condition],fontsize=9);ax[1].set_yticklabels([])
f.subplots_adjust(left=.23,wspace=.2)
ax[0].set(xlabel='Matched minus rival ablation (nats)',title='Reliance on the inherited mode');ax[0].axvline(0,ls=':',color=grey)
ax[1].set(xlabel='Held-out arithmetic accuracy',title='Ability to add');ax[1].xaxis.set_major_formatter(PercentFormatter(1))
key(ax[1],loc='upper right')
end(f,'02_where_commitment_lives','Fresh one-hop children on the two original splits. The confidence-only and wrong-shape-only swaps isolate the correct class probability from the\nconditional distribution over wrong classes. Deleting the founder harmonic holds correct-class mass fixed; entropy can change.')

f,ax=layout(3,'Does the causal result survive a fairer ablation?',
            'The inherited mode matters more even when we remove the same embedding norm from every candidate mode.')
N=json.loads((P/'equal_norm.json').read_text())
for a,mode in zip(ax,(1,7)):
    rows=[r for r in N if r['k']==mode and r['g']==10 and r['arm']=='adaptive']
    fore=[r for r in N if r['k']==mode and r['g']==10 and r['arm']=='frozen_search']
    for j,label,c in [(0,'Inherited mode',colors[str(mode)]),(1,'Rival mode',red),(2,'Off-target mode 3',grey)]:
        dots(a,[.25,.5,1],[mean(r['drops'][i][j] for r in rows) for i in range(3)],c,label)
        for r in rows:a.scatter([1],[r['drops'][-1][j]],c=c,s=15,alpha=.21)
    a.plot([.25,.5,1],[mean(r['drops'][i][0] for r in fore) for i in range(3)],color=muted,ls='--',lw=1.4,label='Inherited / frozen teacher')
    a.set(title=f'Mode {mode} descendants',xlabel='Fraction of the common removal dose',ylabel='Test loss increase (nats)',xticks=[.25,.5,1])
    a.axhline(0,color=grey,ls=':',lw=1)
ax[0].set_ylim(-.03,.31);ax[1].set_ylim(-.03,.31);key(ax[0],loc='upper left')
end(f,'03_equal_dose_causal_ablation','Each seed/model uses the smallest of the three modal embedding norms as its common dose (Frobenius norm). Faint marks: individual seeds at full dose.\nPartial removals are not equivalent to erasing a circuit, but this comparison rejects a simple “more norm removed” explanation for the mean difference.')

f,ax=layout(4,'Can a tiny channel push the lineage the other way?',
            'The same-sized edit favors different computations depending on which frequency receives it.')
for a,mode in zip(ax,('1','7')):
    for arm,label,c in [('live','Live only',grey),('spectral60','Boost intended frequency',green),('rival60','Same dose, rival frequency',red)]:
        dots(a,g,[M['chain'][str(i)][arm][mode]['causal'] for i in g],c,label)
    a.axhline(0,color=muted,lw=1.0);a.set(title=f'Mode {mode} founder',xlabel='Fresh-weight replay handoff',ylabel='Matched minus rival ablation (nats)',xticks=g,ylim=(-.42,.53))
key(ax[0],loc='center right')
end(f,'04_route_not_magnitude','Five packet rows throughout. Each edit preserves its source right-answer probability; intended and rival logit edits are equal-size on a matched packet.\nAfter the first handoff the lineages generate their own packets, so realized perturbation sizes can diverge. Negative contrast means the rival mode matters more.')

f,ax=layout(5,'Can we preserve the mode without giving up accuracy?',
            'A 5% founder blend more than doubles average causal reliance on a newly trained split, at almost no arithmetic cost.',ratios=[1.26,1])
C=M['light']['10'];arms=[('live','Live',grey),('blend05','5% founder blend',green),('blend10','10% founder blend','#057B89'),
      ('floor165','Phase target 1.65','#695585'),('floor190','Phase target 1.90','#8E5A9C'),('floor225','Phase target 2.25','#B7653A'),
      ('late_floor225','Late phase target','#80831C'),('late_rival225','Late rival boost',red),('founder','Founder only','#142C41')]
lv=lambda arm,key:mean(C[arm][k][key] for k in ('1','7'))
a=ax[0]
a.axvspan(lv('live','accuracy')-.02,1,alpha=.08,color=green)
a.axvline(lv('live','accuracy')-.02,ls=':',color=grey)
a.axhline(lv('live','causal')+.10,ls=':',color=grey)
for i,(k,l,c) in enumerate(arms):
    a.scatter(lv(k,'accuracy'),lv(k,'causal'),c=c,s=90 if k in ('live','blend05') else 45,label=l,zorder=4)
a.set(title='Terminal accuracy–preservation tradeoff',xlabel='Arithmetic accuracy',ylabel='Causal mode contrast (nats)',
      xlim=(.84,.974),ylim=(-.41,.49));a.xaxis.set_major_formatter(PercentFormatter(1))
a.text(.943,-.28,'Accuracy\nbudget',fontsize=8,color=muted)
for k,offset in [('blend05',(.002,.035)),('founder',(.003,-.025)),('live',(-.021,-.045)),('late_rival225',(.002,-.035))]:
    l=next(x[1] for x in arms if x[0]==k);a.annotate(l,(lv(k,'accuracy'),lv(k,'causal')),xytext=(lv(k,'accuracy')+offset[0],lv(k,'causal')+offset[1]),fontsize=8)
a=ax[1]
rows=json.loads((P/'mech_confirmC_chain_light.json').read_text())['rows']
for j,k in enumerate((1,7)):
    for i,s in enumerate((31,32,33,34)):
        fz=lambda t:mean(r['causal'] for r in rows if r['g']==10 and r['seed']==s and r['k']==k and r['arm']==t)
        u,v=fz('live'),fz('blend05'); yy=j+(-.18+.12*i)
        a.plot([u,v],[yy,yy],lw=1.4,color=colors[str(k)],alpha=.45)
        a.scatter([u],[yy],edgecolors=colors[str(k)],facecolors='none',s=40,zorder=3)
        a.scatter([v],[yy],color=colors[str(k)],s=42,zorder=3)
a.set(yticks=[0,1],yticklabels=['Mode 1','Mode 7'],ylim=(-.4,1.4),xlabel='Causal mode contrast (nats)',title='A 5% blend helps all 8 paired blocks')
a.axvline(0,ls=':',c=grey)
a.text(.01,.94,'Open: live. Filled: 5% founder blend.',fontsize=8,transform=a.transAxes,color=muted)
end(f,'05_light_anchor_preserves_both','Fresh Split C and seed blocks 31–34, ten additional handoffs; two fresh starts per seed/mode. Dotted lines show the preset balanced-gain threshold.\nGate passes: live 11/16, 5% blend 15/16, 10% blend 16/16. 5% and 10% refer to a probability mixture on each of the same five rows, not additional examples.')
pdf.close()
