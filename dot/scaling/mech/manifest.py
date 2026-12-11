from pathlib import Path
import hashlib, json, collections
import torch
torch.set_num_threads(2)
D=Path(__file__).resolve().parent
files=sorted((D/'checkpoints').glob('*.pt'))
assert len(files)==158,len(files)
rows=[];counts=collections.Counter()
for f in files:
    b=torch.load(f,weights_only=True,map_location='cpu')
    m=len(b['labels']);p=b['modulus']
    assert b['E'].shape==(m,p,48) and b['U'].shape==(m,48,p)
    assert torch.isfinite(b['E']).all() and torch.isfinite(b['U']).all()
    sha=hashlib.sha256()
    with f.open('rb') as h:
        for c in iter(lambda:h.read(1<<20),b''):sha.update(c)
    s=sha.hexdigest()
    counts[b['kind']]+=m
    rows.append(dict(path=f.relative_to(D).as_posix(),modulus=p,kind=b['kind'],checkpoint=b['step'],
                     models=m,labels=b['labels'],sha256=s,bytes=f.stat().st_size))
assert counts=={'lineage':1080,'data':216,'extend':126,'duration':384},counts
replays=[json.loads(p.read_text(encoding='utf8')) for p in (D/'replayed_metrics').glob('verification_*.json')]
assert len(replays)==24 and sum(v['rows'] for v in replays)==1806
maxdelta=max(t for v in replays for t in v['max_abs_diff'].values())
assert maxdelta<=1e-6
m=dict(files=len(rows),models=sum(counts.values()),by_kind=dict(counts),bytes=sum(r['bytes'] for r in rows),replayed_metrics_max_diff=maxdelta,shards=rows)
(D/'CHECKPOINT_MANIFEST.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print({k:v for k,v in m.items() if k!='shards'})



