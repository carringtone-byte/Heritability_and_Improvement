import argparse,json,math
from pathlib import Path
from statistics import mean
from run_recipe_rsi import ARMS
def main():
    a=argparse.ArgumentParser(); a.add_argument('root',type=Path,default=Path('.'),nargs='?');p=a.parse_args().root
    R=[p/'runs'/k for k in ('recipe_mainA','recipe_mainB')]
    aa=[json.loads((r/'test_audit.json').read_text()) for r in R]
    assert all(i['gens']==10 and i['steps']==100 for i in aa)
    assert len(set(s for x in aa for s in x['seeds']))==8
    G=[]
    for g in range(10):
        h=[q['aggregation'][g] for q in aa]; assert all(c['g']==g+1 for c in h)
        G.append({'g':g+1,**{a:{k:mean(c[a][k] for c in h) for k in h[0][a]} for a in ARMS}})
    c=G[-1]; ag=mean(x['end']['adaptive']['gain'] for x in aa)
    changes=[k for x in aa for k in x['g1_to_end_adaptive_by_seed']]
    contrasts={}
    for arm in ARMS[1:]:
        v=[k for x in aa for k in x['end'][arm]['paired_vs_adaptive']['accuracy']]
        non=[u for u in v if abs(u)>1e-8]; pos=sum(u>0 for u in non); N=len(non)
        pval=min(1.,2*sum(math.comb(N,j) for j in range(min(pos,N-pos)+1))/2**N)
        contrasts[arm]={'mean':mean(v),'positive':pos,'seed_values':v,'sign_p_descriptive':pval}
    gates={'within_gain':ag>=.05,'alignment':c['adaptive']['gate_rate']>=.75}
    for k in ('global_random','frozen_search'):
        gates[k]=contrasts[k]['mean']>=.02 and contrasts[k]['positive']>=7
    fac=[json.loads((r/'factorial.json').read_text()) for r in R] if all((r/'factorial.json').exists() for r in R) else []
    cf={'cells':{k:{m:mean(f['cells'][k][m] for f in fac) for m in fac[0]['cells'][k]} for k in fac[0]['cells']},
        'effects':{k:{m:mean(f['effects'][k][m] for f in fac) for m in fac[0]['effects'][k]} for k in fac[0]['effects']}} if fac else None
    o=dict(series=G,gate=gates,overall=all(gates.values()),adaptive_gain=ag,adaptive_change_seed=changes,
           differences=contrasts,factorial=cf,branch_count=16,split_stats=[{'train':x['train'],'val':x['validation'],'test':x['test']} for x in aa])
    (p/'RECIPE_SUMMARY.json').write_text(json.dumps(o,indent=2,allow_nan=False))
    print(json.dumps(dict(first=G[0],last=G[-1],gate=gates,changes=changes,gain=ag,contrasts=contrasts,factorial=cf)))
if __name__=='__main__':main()
