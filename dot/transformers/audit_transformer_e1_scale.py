"""Audit a completed scaling run and optionally score its frozen test partition."""
import argparse, hashlib, json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformer_e1_scale import ARMS, MODES, T, evaluate, handoff, savejson, shuffle
from transformer_calibration import ArithmeticTransformer, label, split


def audit(root, device, test=False):
    cfg=json.loads((root/'manifest.json').read_bytes())
    result=json.loads((root/'result.json').read_bytes())
    assert result['locked_test'] is False, 'Training must not score the test partition'
    p=cfg['p']
    assert len(result['roots'])==len(cfg['roots'])
    if test:
        assert cfg.get('purpose')=='confirmatory'
        assert cfg['generations']==10 and len(cfg['roots'])>=3
    torch.set_num_threads(2)
    models=0
    scored=[]
    for (seed, ds), record in zip(cfg['roots'],result['roots']):
        assert (record['root'],record['split'])==(seed,ds)
        tr,_,te=split(p,ds,cfg['fraction'])
        packet=handoff(tr,p).to(device)
        assert packet.tolist()==record['packet']
        y=label(packet,p)
        te=te.to(device) if test else None
        d=root/str(seed)
        files={f'founder_{k}.pt' for k in MODES}
        files|={f'g{g:02d}_{a}.pt' for g in range(1,cfg['generations']+1) for a in ARMS}
        assert {f.name for f in d.glob('*.pt')}==files
        def ck(name, row, seed, found, incoming):
            nonlocal models
            f=d/(name+'.pt')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256'],f
            z=torch.load(f,map_location=device,weights_only=True)
            assert z['seed']==seed and z['found']==found and z['config']==cfg and z['test'] is None,f
            if incoming is None:
                assert z['incoming'] is None,f
            else:
                torch.testing.assert_close(z['incoming'],incoming,rtol=1e-5,atol=1e-7)
            m=ArithmeticTransformer(p,cfg['d'],4,cfg['activation']).to(device)
            m.load_state_dict(z['model'])
            with torch.no_grad():
                rebuilt=(m(packet)/T).softmax(-1)
            torch.testing.assert_close(z['outgoing'],rebuilt,rtol=2e-4,atol=1e-6)
            models+=1
            return z['outgoing'],evaluate(m,te,True) if test else None
        g0, founders={},{}
        for k in MODES:
            g0[k],founders[k]=ck(f'founder_{k}',record['founders'][str(k)],seed,k,None)
        prior={}
        generations=[]
        for g,row in enumerate(record['generations'],1):
            rr={}
            for a in ARMS:
                k=int(a[-1]) if a!='hard' else None
                target=F.one_hot(y,num_classes=p).float() if k is None else (
                    g0[k] if g==1 or a.startswith('replay') else prior[a])
                if a.startswith('shuffle'):
                    target=shuffle(target,y,seed+17431*g)
                prior[a],rr[a]=ck(f'g{g:02d}_{a}',row[a],seed+100003*g,None,target)
            generations.append(rr)
        scored.append(dict(root=seed,split=ds,founders=founders,generations=generations))
    print(f'Audited {models} checkpoints, exact roster, hashes, and packet provenance.',flush=True)
    return dict(modulus=p,models=models,test_scored=test,roots=scored) if test else dict(modulus=p,models=models,test_scored=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--test',action='store_true')
    a=ap.parse_args()
    out=a.root/('heldout_test.json' if a.test else 'provenance_audit.json')
    savejson(out,audit(a.root,a.device,a.test))


if __name__=='__main__': main()

