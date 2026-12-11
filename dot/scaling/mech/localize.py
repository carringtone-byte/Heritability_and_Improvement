"""Paired localization of the learned weight changes (not a parameter-space attribution)."""
from pathlib import Path
import sys,json,math
import torch
D=Path(__file__).resolve().parent
CP=D/'checkpoints'
sys.path.insert(0,str(D.parent))
from run_scale import P,SEEDS,split

def measure(p,dev):
    packed={s:split(p,s,dev)[2].unique().long() for s in SEEDS}
    rows=[]
    for path in sorted(CP.glob(f'*_{p}_*.pt')):
        if not path.name.startswith(('lineage','duration')):continue
        d=torch.load(path,map_location=dev,weights_only=True)
        for i,(s,a) in enumerate(d['labels']):
            if not a.startswith('live'):continue
            j=d['labels'].index([s,'shuffle'+a[-1]])
            lv=d['E'][i]; co=d['E'][j]
            locus=packed[s]
            delta=(lv-co).square().sum(-1)
            row_energies=lv.square().sum(-1)
            base={'kind':d['kind'],'p':p,'step':d['step'],'seed':s,'mode':int(a[-1]),'packet_tokens':len(locus)}
            frac=float(delta[locus].sum()/delta.sum().clamp_min(1e-15))
            base.update(packet_delta_energy_frac=frac,concentration_multiple=frac/(len(locus)/p),
                        embedding_packet_energy_frac=float(row_energies[locus].sum()/row_energies.sum()),
                        E_pair_delta_rms=float(delta.mean().sqrt()/math.sqrt(lv.shape[-1])),
                        U_pair_delta_rms=float((d['U'][i]-d['U'][j]).square().mean().sqrt()))
            rows.append(base)
    (D/f'local_{p}.json').write_text(json.dumps(rows,indent=2),encoding='utf8')

if __name__=='__main__':
    torch.set_num_threads(2)
    for p in P:measure(p,torch.device('cpu'))

