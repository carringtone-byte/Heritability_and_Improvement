"""Rerun deterministic controller state transitions and inventory verified bank weights."""
import json,hashlib
from pathlib import Path
from controller import D,MODS,WS,SEEDS,load,evolve
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()
st=0
checks=[]
for p in MODS:
    old=json.loads((D/'results'/f'lineages_{p}.json').read_text(encoding='utf8'))
    data=load(p,'train')
    assert data[-1]==old['train_bank_sha256']
    for run in old['runs']:
        expected=evolve(p,run['weight'],run['seed'],data)
        assert expected==run['trace'],p
        st+=len(expected)
    assert len(old['runs'])==len(WS)*len(SEEDS)
folder=D/'bank'/'weights'
r=[json.loads(f.read_text(encoding='utf8')) for f in folder.glob('*_verified.json')]
t=list(folder.glob('*.pt'))
assert len(r)==18 and len(t)==90 and sum(a['models'] for a in r)==2160
assert st==3960
assert max(x['replay_max_delta'] for x in r)<1e-6
files=[*sorted(t),*sorted((D/'bank').glob('*.json')),*sorted((D/'results').glob('lineages_*.json'))]
j=dict(controller_states_exact_replay=st,bank_students=2160,bank_shards=len(t),bank_metric_max_abs_replay_delta=max(x['replay_max_delta'] for x in r),
       files=[dict(path=f.relative_to(D).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in files])
(D/'results'/'RSI3_Replay_Manifest.json').write_text(json.dumps(j,indent=2),encoding='utf8')
print({k:v for k,v in j.items() if k!='files'})

