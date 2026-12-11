from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
D=Path(__file__).resolve().parent
J=lambda k:json.loads((D/k).read_text(encoding='utf8'))
P=np.array([31,61,127,251,499,997])
summ=[]
for p in P:
    name=f'audit_{p}.json'
    j=J(name if (D/name).exists() else f'live_{p}.json')
    g=[r for r in j['rows'] if r['kind']=='lineage' and r['step']==10 and r['arm'].startswith('live')]
    long=[r for r in j['rows'] if r['kind']=='duration' and r['step']==(8192 if p>=499 else 4096) and r['arm'].startswith('live')]
    names=j['structure_names']; l=len(g)
    def get(rows,field):
        return [r['structure'][names.index(field)] for r in rows]
    def fields(rows,variant,i):
        return [r['metrics'][variant][i] for r in rows]
    def group(rows,idx,field):
        vals=[]
        for s in sorted(set(r['seed'] for r in rows)):
            data=[r for r in rows if r['seed']==s]
            c=sum(r['counts'][idx] for r in data)
            vals.append(None if c==0 else sum(r['strata'][idx][field] for r in data)/c)
        return vals
    a=J(f'population_lineage_{p}.json'); b=J(f'exclude_{p}.json'); c=J(f'twirl_{p}.json')
    aL=[i for i,(s,arm) in enumerate(a['labels']) if arm.startswith('live')]
    aS=[i for i,(s,arm) in enumerate(a['labels']) if arm.startswith('shuffle')]
    def ss(a,ids):
        return [a[i] for i in ids]
    ranks={e:ss(a['metrics'][e],aL) for e in ('all','train','except_packet','never_train')}
    loc=[x for x in J(f'local_{p}.json') if x['kind']=='lineage' and x['step']==10]
    H=J(f'harmonic_{p}.json')
    h=[r for r in H if r['arm'].startswith('live')]
    aa=J(f'population_duration_{p}.json')
    xx=[i for i,(s,arm) in enumerate(aa['labels']) if arm.startswith('live')]
    ranges=lambda rows,v:[min(rows),max(rows)] if rows else v
    summ.append(dict(p=int(p),triad_share=get(g,'triad_variance_share'),target_share=get(g,'target_share_of_triads'),
          G1long_triad_share=get(long,'triad_variance_share'),target_amplitude=get(g,'target_cos_amplitude'),
          target_phase=get(g,'target_sin_amplitude'),input_energy=get(g,'target_input_energy_share'),
          output_energy=get(g,'target_output_energy_share'),g10_trainlike_ranks=[r[0] for r in ranks['all']],
          g10_never_ranks=[r[0] for r in ranks['never_train']],g10_never_shuffle=[a['metrics']['never_train'][i][0] for i in aS],
          g1long_never_ranks=[aa['metrics']['never_train'][i][0] for i in xx],g10_without_packet=[r[0] for r in ranks['except_packet']],
          train_margins=[r[1] for r in ranks['train']],all_margins=[r[1] for r in ranks['all']],never_margins=[r[1] for r in ranks['never_train']],
          never_amplitudes=[r[2] for r in ranks['never_train']],target_rank=[r['rank_target'] for r in h],
          all_other_rank=[r['rank_remaining'] for r in h],
          min_modes=[next(t[0] for t in r['top_mode_path'] if t[1]==1) for r in h],
          original_acc=fields(g,'full',0),off_diagonal_acc=fields(g,'without_triads',0),
          exact_donor_swap_acc=fields([r for r in j['rows'] if r['kind']=='lineage' and r['step']==10 and r['arm'].startswith('shuffle')],'swap_paired_triads',0),
          component_acc=fields(g,'target_input_only',0),
          normmatched=[[r['metrics'][f'match_delete_{e}'][1]-r['metrics']['full'][1] for e in ('target','rival','off')] for r in g],
          matched_norm=get(g,'matched_delete_embedding_norm'),
          packet_ablate=get(g,'packet_marker_target_ablate_drop'),
          localization_multiple=[r['concentration_multiple'] for r in loc],
          localization_fraction=[r['packet_delta_energy_frac'] for r in loc],
          strata=[group(g,e,2) for e in range(5)],
          stricter_finite=ss(b['finite_never'],aL),matched_control_finite=ss(b['finite_never'],aS),
          unrestricted_finite=ss(c['monte_carlo'][-1]['metrics'],aL),
          restricted_count=ss(b['never_mean_translations'],aL)))
(D/'MECH_SUMMARY.json').write_text(json.dumps(summ,indent=2),encoding='utf8')
m=lambda p,key:float(np.mean(next(q for q in summ if q['p']==p)[key]))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.18,'pdf.fonttype':42})
bg='#153343';blue='#23659d';teal='#008472';orange='#bc552b';gray='#5d7484'
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
fig.suptitle('What the scaling models actually learned',fontsize=21,fontweight='bold',color=bg)
a,b,c,d=ax.ravel()
def paxis(ax):
    ax.set_xscale('log',base=2);ax.set_xticks(P,[str(p) for p in P]);ax.set_xlabel('Prime modulus')
a.set_title('A   Coherent arithmetic is a smaller logit component',loc='left',weight='bold')
for key,label,col in [('triad_share','G10 · 256 updates per child',teal),('G1long_triad_share','G1 · longer training',blue)]:
    vals=[s[key] for s in summ]
    if not all(vals):continue
    means=np.array([np.mean(r) for r in vals])*100
    e=np.stack([means-np.array([min(r) for r in vals])*100,np.array([max(r) for r in vals])*100-means])
    a.errorbar(P,means,yerr=e,c=col,fmt='o-',capsize=3,label=label)
a.set_yscale('log');a.set_ylabel('Exact arithmetic share of centered logit energy (%)');paxis(a);a.legend(frameon=False)
b.set_title('B   Mod 997: the sharp peak comes from training pairs',loc='left',weight='bold')
j=J('population_lineage_997.json');xx=np.arange(-16,17)
for key,label,col in [('all','Full orbit average',teal),('except_packet','Exclude five packet rows',blue),('never_train','Exclude all training pairs',orange)]:
    rows=[]
    for v,(seed,name) in zip(j['profiles'][key],j['labels']):
        if not name.startswith('live'):continue
        k=int(name[-1]);rows.append(np.array(v)[xx*pow(k,-1,997)%997])
    b.plot(xx,np.mean(rows,0),color=col,label=label,ls='--' if key=='except_packet' else '-')
b.axvline(0,ls=':',color=gray,lw=1)
b.set(xlabel='Residual in target-mode phase bins (correct = 0)',ylabel='Mean centered logit')
b.legend(frameon=False)
c.set_title('C   Exact projection rank with training translations removed',loc='left',weight='bold')
for key,label,col,mark in [('g10_trainlike_ranks','All translations · G10',teal,'o'),('g10_never_ranks','Never trained · G10 live',orange,'s'),('g10_never_shuffle','Never trained · G10 shuffled',gray,'v'),('g1long_never_ranks','Never trained · long G1 live',blue,'D')]:
    means=[np.mean(s[key]) for s in summ]
    c.plot(P,means,marker=mark,c=col,label=label)
c.set_yscale('log');paxis(c);c.set_ylabel('Mean rank of the true residual (1 = best)')
c.legend(frameon=False,fontsize=8)
d.set_title('D   Approximate averaging changes the verdict',loc='left',weight='bold')
for key,label,col in [('unrestricted_finite','All translated queries',teal),('stricter_finite','Training queries rejected',orange)]:
    means=np.array([np.mean([x[0] for x in s[key]]) for s in summ])*100
    d.plot(P,means,marker='o',c=col,label=label)
d.set(ylim=(-4,104),ylabel='G10 top-1 with up to 2,048 translations (%)');paxis(d)
d.legend(frameon=False)
fig.savefig(D/'Scaling_Mechanism_Atlas.pdf')
fig.savefig(D/'Scaling_Mechanism_Atlas.png',dpi=180)

