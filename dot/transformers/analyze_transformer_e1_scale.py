"""Apply the frozen mod-61 gate and preserve raw paired and mode-resolved effects."""
import argparse,json
from pathlib import Path
from statistics import mean
from transformer_e1_scale import MODES, ARMS, savejson

MARKS=('spectral','causal')


def analyze(data):
    assert data['test_scored'] and len(data['roots'])>=3
    roots=data['roots']
    sign=lambda k: 1 if k==1 else -1
    founders=[]
    for r in roots:
        f=r['founders']
        a=[f[str(k)]['accuracy'] for k in MODES]
        g=min(a)>=.90 and max(a)-min(a)<=.05+1e-12 and all(
            sign(k)*f[str(k)][m]>0 for k in MODES for m in MARKS)
        founders.append(dict(root=r['root'],accuracy=a,pass_gate=g))
    generations=[]
    for g in range(10):
        paired=[]
        for r in roots:
            b=r['generations'][g]
            assert set(b)==set(ARMS)
            rows=[]
            for k in MODES:
                a=b[f'soft{k}']
                cs={c:{m:sign(k)*(a[m]-b[f'{c}{k}'][m]) for m in MARKS}
                    for c in ('shuffle','replay')}
                rows.append(dict(mode=k,accuracy=a['accuracy'],signed_spectral=sign(k)*a['spectral'],
                                 signed_causal=sign(k)*a['causal'],contrasts=cs))
            paired.append(dict(root=r['root'],modes=rows,hard_accuracy=b['hard']['accuracy'],
                               live_minus_shuffle={m:mean(z['contrasts']['shuffle'][m] for z in rows) for m in MARKS}))
        marks={m:[r['live_minus_shuffle'][m] for r in paired] for m in MARKS}
        a=[z['accuracy'] for r in paired for z in r['modes']]
        generations.append(dict(generation=g+1, roots=paired, live_accuracy_mean=mean(a),
                                live_accuracy_min=min(a), marks_mean={m:mean(v) for m,v in marks.items()},
                                all_blocks_positive={m:min(v)>0 for m,v in marks.items()}))
    e=generations[-1]
    gates=dict(founders=all(r['pass_gate'] for r in founders),arithmetic=e['live_accuracy_min']>=.90,
               **{m:e['all_blocks_positive'][m] and e['marks_mean'][m]>=.10 for m in MARKS})
    return dict(modulus=data['modulus'],founders=founders,gates=gates,sustained_gate=all(gates.values()),generations=generations)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    a=ap.parse_args()
    z=analyze(json.loads((a.root/'heldout_test.json').read_bytes()))
    savejson(a.root/'analysis.json',z)
    print(z['gates'],z['generations'][-1]['marks_mean'],flush=True)

