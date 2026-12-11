import argparse,json,math
from pathlib import Path
from statistics import mean,median
P=argparse.ArgumentParser(); P.add_argument('run',type=Path); P.add_argument('--publish',action='store_true'); a=P.parse_args()
d=a.run; design=json.loads((d/'design.json').read_text()); seeds=design['seeds']
def read(g):
    f=d/f'g{g:02d}.json'
    if not f.exists():return None,None
    x=json.loads(f.read_text())
    assert x['generation']==g
    return {(s,k):r for (s,k),r in zip(x['arms'],x['trace'][-1]['rows'])},x
rows=[]
found,fd=read(0)
fg=[] if found is None else [{'seed':s,'accuracies':[found[s,1]['test'],found[s,7]['test']],
    'spectral':[found[s,1]['score'],found[s,7]['score']],
    'causal':[found[s,1]['causal_score'],found[s,7]['causal_score']],
    'pass':min(found[s,1]['test'],found[s,7]['test'])>=.9 and abs(found[s,1]['test']-found[s,7]['test'])<=.05
    and found[s,1]['score']>0>found[s,7]['score'] and found[s,1]['causal_score']>0>found[s,7]['causal_score']} for s in seeds]
prev_init=fd['initial_hashes'] if fd else None
for g in range(1,design['generations']+1):
    z,x=read(g)
    if z is None:break
    assert x['initial_hashes']!=prev_init
    prev_init=x['initial_hashes']
    def contrast(f,arm):
        return [z[s,arm+'1'][f]-z[s,arm+'7'][f] for s in seeds]
    def groups(f):
        ss,sh,re=[contrast(f,arm) for arm in ('soft','shuffle','replay')]
        return {'soft_seeds':ss,'shuffled_seeds':sh,'replay_seeds':re,
                'soft_minus_shuffled':[b-c for b,c in zip(ss,sh)],
                'means':{k:mean(v) for k,v in [('soft',ss),('shuffle',sh),('replay',re),('diff',[b-c for b,c in zip(ss,sh)])]}}
    ca,sp=groups('causal_score'),groups('score')
    acc={k:mean(z[s,k]['test'] for s in seeds) for k in design['arms']}
    chance={k:[next((t['step'] for t in x['trace'] if t['rows'][j*len(design['arms'])+i]['test']>=.9),None)
               for j in range(len(seeds))] for i,k in enumerate(design['arms'])}
    d90={k:[next((t['step'] for t in x['trace'] if t['rows'][j*len(design['arms'])+i]['train']>=.99),None)
               for j in range(len(seeds))] for i,k in enumerate(design['arms'])}
    rows.append(dict(g=g,accuracy=acc,soft_all_competent=all(z[s,k]['test']>=.9 for s in seeds for k in ('soft1','soft7')),
        spectral=sp,causal=ca,test_cross90=chance,train_cross99=d90))
ok=False
if rows and rows[-1]['g']==10 and len(seeds)==4:
    t=rows[-1]
    ok=all(x['pass'] for x in fg) and t['soft_all_competent'] and all(min(t[f]['soft_minus_shuffled'])>0 and t[f]['means']['diff']>=.10 for f in ('spectral','causal'))
s={'seeds':seeds,'modulus':design['mod'],'founder_gates':fg,'generations':rows,'g10_preregistered_positive':ok}
if a.publish:
    (d/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf8')
    lines=['# Fourier inheritance: run summary','',f"Modulus {design['mod']}; seeds {seeds}. Positive G10 gate: {ok}.",'',
    '| Generation | Mean soft accuracy k1 / k7 | Hard | Spectral soft minus shuffle | Causal soft minus shuffle (nats) |',
    '|---|---:|---:|---:|---:|']
    for x in rows:
        p=x['accuracy'];lines.append(f"| {x['g']} | {p['soft1']:.1%} / {p['soft7']:.1%} | {p['hard']:.1%} | {x['spectral']['means']['diff']:+.3f} | {x['causal']['means']['diff']:+.3f} |")
    lines+=['','Exact contrasts and seed-wise results are in summary.json. Convergence timing is interval-censored by recorded checkpoints.']
    (d/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps(s))
