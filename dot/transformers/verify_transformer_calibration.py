"""Audit saved Transformer calibration weights and immutable grouped splits."""
import argparse,hashlib,json,math
from pathlib import Path
import torch
from transformer_calibration import ArithmeticTransformer, mdata, split
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('version',choices=('v1','v2'));a=p.parse_args()
    cfg_file=D/('transformer_calibration_lock.json' if a.version=='v1' else 'transformer_calibration_lock_v2.json')
    result_dir=D/'transformer_runs'/('locked_calibration' if a.version=='v1' else 'locked_calibration_v2')
    g=json.loads((result_dir/'gate.json').read_bytes())
    assert sha(cfg_file.read_bytes())==g['config_sha256']
    q=json.loads(cfg_file.read_bytes())
    out=[]
    worst=0.
    torch.set_num_threads(2)
    for (seed,s),r in zip(q['roots'],g['rows'],strict=True):
        c=r['config'];assert c['seed']==seed and c['split']==s and c['read_test']
        base=result_dir/str(seed)
        pairs=split(c['p'],s,c['fraction'])
        assert [sha(x.numpy().tobytes()) for x in pairs]==r['split_sha256']
        model=ArithmeticTransformer(c['p'],c['d'],4,c['activation']).to(c['device'])
        for i,j in enumerate(r['history']):
            f=base/f"step_{j['step']:06d}.pt";raw=f.read_bytes();weight_hash=sha(raw)
            z=torch.load(f,map_location=c['device'],weights_only=True)
            assert z['config']==c and z['step']==j['step']
            model.load_state_dict(z['model'])
            check=[(pairs[k],j[n]) for k,n in [(0,'train'),(1,'validation')]]
            if i==len(r['history'])-1:
                assert weight_hash==r['endpoint_checkpoint_sha256']
                check.append((pairs[2],r['test']))
            for x,claimed in check:
                again=mdata(model,x.to(c['device']))
                e=max(abs(again[k]-claimed[k]) for k in again); worst=max(worst,e)
                assert e<=1e-6,(f,again,claimed)
            out.append(dict(seed=seed,step=j['step'],sha256=weight_hash))
    o=dict(version=a.version,arithmetic_pass=g['arithmetic_pass'],count=len(out),max_delta=worst,checkpoints=out)
    f=result_dir/'verification.json';tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,indent=2),encoding='utf8');tmp.replace(f)
    print({k:v for k,v in o.items() if k!='checkpoints'})
if __name__=='__main__':main()
