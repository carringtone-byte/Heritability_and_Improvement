"""Summarize the dose audit with paired seed inference and generate four diagnostic figures."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

P=Path('blend_mech')
PANELS=(('recipe_mainA','report_seed_A'),('recipe_mainB','report_seed_B'),('mech_confirmC','report_seed_C'))
DOSE=(0,5,10,30,50,70,100)
def res(s):
 return [sum([json.loads((P/f'{i}_{s}.json').read_text())['rows'] for i in p],[]) for p in PANELS]
M,S,W=(res(p) for p in ('dose_audit','packet_splice','withdrawal'))
boot=np.random.default_rng(582771).integers(5,size=(3,16000,5))
def blocks(dataset,which,val,mode=None):
 group=defaultdict(list)
 for pi,xs in enumerate(dataset):
    for r in xs:
       if which(r) and (mode is None or r['k']==mode):group[pi,r['seed']].append(val(r))
 out=[[np.mean(group[i,s],axis=0) for j,s in sorted(group) if i==j] for i in range(3)]
 assert all(len(x)==5 for x in out),(len(group),[len(o) for o in out])
 return np.array(out)
def CI(v):
 y=np.mean([np.mean(a[b],axis=1) for a,b in zip(v,boot)],axis=0)
 return np.stack([v.mean((0,1)),*np.quantile(y,[.025,.975],axis=0)],axis=-1).tolist()
def fn(r):
 t=r['interventions']
 return [r['clean'],r['clean_ce'],r['mode_causal'],r['packet_discriminative'],r['packet_true'],
          r['embedding_target_fraction'],r['matched_triad_share'],r['effective_triads'],
          *r['equal_norm'],*(t[x]['acc'] for x in ('own','rest','rival_removed','own_rest_no_cross')),
          t['rest']['rescues']/r['n_test'],t['rest']['losses']/r['n_test'],*r['heldout_parts'],
          float(r['dominant_triad']==r['k'])]
fns=('accuracy','ce','signed_causal','packet_gap','packet_conf','embed_share','triad_share','effective_triads',
     'equal_target','equal_rival','equal_k3','target_only_acc','rest_acc','rival_removed_acc','no_cross_acc',
     'rest_rescue','rest_loss','full_amp','target_amp','rest_amp','cross_amp','dominant')
def write(r):return dict(zip(fns,r))
D={};COM={}
for q in ('1','7','pool'):
 mode=None if q=='pool' else int(q)
 D[q]={};COM[q]={}
 for a in DOSE:
    z=blocks(M,lambda r:r['g']==10 and r['arm']==f'p{a:02d}',fn,mode)
    v=blocks(M,lambda r:r['g']==10 and r['arm']=='p00',fn,mode)
    D[q][a]={'estimate':write(CI(z)),'vs0':write(CI(z-v))}
    one={}
    for c in ('live','confidence','shape','blended'):
       zs=blocks(S,lambda r:r['condition']==c and r['arm']==f'p{a:02d}',lambda r:[r['accuracy'],r['causal']],mode)
       one[c]=zs
    COM[q][a]={'level':{k:CI(v) for k,v in one.items()},'differences':{k:CI(v-one['live']) for k,v in one.items()},
               'interaction':CI(one['blended']-one['confidence']-one['shape']+one['live'])}
CL={}
for a in (0,5,10,30,100):
 CL[a]={}
 for g in range(1,6):
    which=lambda r:r['original_dose']==a and r['g']==g
    test=lambda r:[r['accuracy'],r['causal']]
    keep=blocks(W,lambda r:which(r) and r['arm']=='keep',test)
    drop=keep if a==0 else blocks(W,lambda r:which(r) and r['arm']=='withdraw',test)
    plain=blocks(W,lambda r:r['original_dose']==0 and r['g']==g,test)
    CL[a][g]=dict(keep=CI(keep),withdraw=CI(drop),withdraw_vs_keep=CI(drop-keep),withdraw_vs_never=CI(drop-plain))
Stats={'model':D,'splice':COM,'withdrawal':CL,'seed_blocks':15}
(P/'AUDIT_SUMMARY.json').write_text(json.dumps(Stats,indent=2,allow_nan=False))
for a,r in D['pool'].items():
 e=r['estimate']; w=COM['pool'][a]['differences']; print(a,[round(e[k][0],4) for k in ('packet_gap','embed_share','triad_share','effective_triads','target_only_acc','rest_acc','equal_target','equal_rival','rest_rescue','rest_loss')], 'splice',w['confidence'],w['shape'])
for a,z in CL.items():print('withdraw',a,z[5])

# All plots share the same quantitative seed intervals.
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.20,'figure.facecolor':'#F8FAFA','axes.facecolor':'#F8FAFA','font.size':10})
colors=['#007388','#B35628']; green='#00836C'; grey='#667A82'; red='#A6464D'
def ebs(ax,x,y,tag,c,sc=1):
    z=np.asarray(y)*sc
    ax.errorbar(x,z[:,0],yerr=np.maximum(0,[z[:,0]-z[:,1],z[:,2]-z[:,0]]),fmt='o-',capsize=3,c=c,label=tag,lw=1.7)
def chart(ax,lab,func,sc=1):
    for k,c in zip((1,7),colors):
       vals=[func(D[str(k)][d]['estimate']) for d in DOSE];ebs(ax,DOSE,vals,f'Mode {k}',c,sc)
    ax.set(xlabel='Founder probability weight (%)',ylabel=lab,xticks=DOSE); ax.legend(frameon=False,fontsize=8)
def save(pdf,f,name):
    f.savefig(P/f'{name}.png',dpi=170);pdf.savefig(f);plt.close(f)
with PdfPages(P/'Founder_Blend_Mechanism_Atlas.pdf') as pdf:
 f,ax=plt.subplots(2,2,figsize=(11.6,7.2),layout='constrained'); f.suptitle('01  /  From teaching packet to learned mechanism',fontsize=17,weight='bold')
 for a,m,l,sc in zip(ax.flat,('packet_gap','embed_share','triad_share','signed_causal'),
                     ('Intended minus rival probability moment','Embedding energy in target mode (%)','Target share of diagonal triad energy (%)','Matched minus rival ablation (nats)'),(1,100,100,1)):
    chart(a,l,lambda q:q[m],sc)
 save(pdf,f,'01_Packet_to_Circuit')
 f,ax=plt.subplots(1,2,figsize=(11.6,5),layout='constrained');f.suptitle('02  /  Complement circuits and equal-norm lesions',fontsize=17,weight='bold')
 for n,lab,col in [('accuracy','Full model',green),('target_only_acc','Only intended input mode',red),('rest_acc','Without intended input mode',grey)]:
    ebs(ax[0],DOSE,[D['pool'][d]['estimate'][n] for d in DOSE],lab,col,100)
 ax[0].set(ylabel='Held-out accuracy (%)',xlabel='Founder weight (%)',xticks=DOSE);ax[0].legend(frameon=False)
 for n,lab,col in [('equal_target','Matched intended mode',green),('equal_rival','Matched rival mode',red),('equal_k3','Matched off-target mode 3',grey)]:
    ebs(ax[1],DOSE,[D['pool'][d]['estimate'][n] for d in DOSE],lab,col)
 ax[1].set(ylabel='Held-out cross-entropy increase (nats)',xlabel='Founder weight (%)',xticks=DOSE);ax[1].legend(frameon=False)
 save(pdf,f,'02_Circuit_Ablations')
 f,ax=plt.subplots(1,2,figsize=(11.6,5),layout='constrained');f.suptitle('03  /  What carries the dose effect? A same-parent packet swap',fontsize=17,weight='bold')
 for k,lab,col in [('confidence','Correct-class probability only',grey),('shape','Wrong-answer shape only',green),('blended','Both (original blend)',red)]:
    for j in (0,1):ebs(ax[j],DOSE,[COM['pool'][d]['differences'][k][j] for d in DOSE],lab,col,100 if not j else 1)
 for j in (0,1):
    ax[j].set(xlabel='Founder weight in source blend (%)',ylabel=('Arithmetic change (pp)' if not j else 'Causal mode contrast change (nats)'),xticks=DOSE)
    ax[j].axhline(0,c=grey,ls=':');ax[j].legend(frameon=False,fontsize=8)
 save(pdf,f,'03_Confidence_vs_Shape')
 f,ax=plt.subplots(1,2,figsize=(11.6,5),layout='constrained');f.suptitle('04  /  Does an inherited mode persist after withdrawal?',fontsize=17,weight='bold')
 for d,col in [(5,'#007B80'),(10,'#80529C'),(30,'#BA5B28'),(100,'#163846')]:
    ebs(ax[0],list(range(1,6)),[CL[d][g]['withdraw_vs_never'][1] for g in range(1,6)],f'Previously {d}%',col)
    ebs(ax[1],list(range(1,6)),[CL[d][g]['withdraw_vs_keep'][1] for g in range(1,6)],f'Previously {d}%',col)
 for j in (0,1):
    ax[j].set(xlabel='Fresh-weight handoff after withdrawal',ylabel=('Causal contrast vs never anchored (nats)' if j==0 else 'Causal contrast vs continued anchor (nats)'),xticks=range(1,6))
    ax[j].axhline(0,c=grey,ls=':');ax[j].legend(frameon=False,fontsize=8)
 save(pdf,f,'04_Anchor_Withdrawal')
