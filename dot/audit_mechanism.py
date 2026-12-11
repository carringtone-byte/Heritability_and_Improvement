"""Independent exact mechanism decomposition for the bilinear run."""
import argparse,json,math
from pathlib import Path
import torch
from run_rsi_v4 import Batched,modes,remove

def main():
    a=argparse.ArgumentParser(); a.add_argument('run',type=Path); z=a.parse_args(); p=z.run
    torch.set_num_threads(2)
    d=json.loads((p/'design.json').read_text()); mod=d['mod']; assert d['activation']=='bilinear'
    test=torch.tensor(d['test_pairs']); y=test.sum(-1)%mod
    kks=(y[:,None]-torch.arange(mod))*(2*math.pi/mod)
    center=lambda t:t-t.mean(-1,keepdim=True)
    ac=lambda pred: (pred.argmax(-1)==y).float().mean(-1)
    out={}
    with torch.no_grad():
        for f in sorted(p.glob('g*.json')):
            stage=json.loads(f.read_text()); R=stage['arms']
            m=Batched(mod,[0]*len(R),'cpu','bilinear')
            m.load_state_dict(torch.load(f.with_suffix('.pt'),map_location='cpu',weights_only=True))
            clean=m(test)
            old=torch.tensor([r['test'] for r in stage['trace'][-1]['rows']])
            assert (ac(clean)-old).abs().max()<=2/len(test)+1e-6, 'CPU/GPU checkpoint score mismatch'
            E=m.w[0]; c=center(clean)
            rows=[{'arm':k,'seed':s,'clean':float(a)} for (s,k),a in zip(R,ac(clean))]
            for k in (1,7,3):
                b=modes(mod,k,'cpu')
                alone=torch.cat([b@(b.T@E[:,:mod]),torch.zeros_like(E[:,mod:])],dim=1)
                only=m(test,emb=alone); without=m(test,emb=remove(E,mod,k))
                cross=center(clean-only-without)
                probe=(kks*k).cos()
                full_cos=(c*probe).mean((1,2)); own_cos=(center(only)*probe).mean((1,2))
                cross_cos=(cross*probe).mean((1,2))
                denom=c.square().mean((1,2)).sqrt().clamp(min=1e-9)
                for i,r in enumerate(rows):
                    r[f'k{k}']={'only_acc':float(ac(only)[i]),'without_acc':float(ac(without)[i]),
                               'only_cos':float(own_cos[i]),'full_cos':float(full_cos[i]),
                               'cross_cos':float(cross_cos[i]),'cross_rms_ratio':float(cross[i].square().mean().sqrt()/denom[i])}
            out[str(stage['generation'])]=rows
    (p/'mechanism.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    print('verified generations:', ','.join(out))
if __name__=='__main__':main()
