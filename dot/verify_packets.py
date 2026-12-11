"""Verify packet generations and distinct seeded initializations using only exported run data."""
from pathlib import Path
import argparse,json
import numpy as np
p=argparse.ArgumentParser();p.add_argument('run',type=Path);w=p.parse_args().run
d=json.loads((w/'design.json').read_text()); mod=d['mod']; seeds=d['seeds']; ar=d['arms']; n=len(seeds); G=d['generations']
T=d['temp']
allg=[json.loads((w/f'g{i:02d}.json').read_text()) for i in range(G+1)]
dist=lambda u:(lambda e:e/e.sum(axis=-1,keepdims=True))(np.exp((u-u.max(-1,keepdims=True))/T))
read=lambda z:np.array(z['packets'],dtype=float).reshape(n,-1,5,mod)
y=np.sum(np.array(d['handoff']),axis=-1)%mod
fs=read(allg[0]); src=dist(fs)
assert len({tuple(x['initial_hashes']) for x in allg})==G+1
for i in range(1,G+1):
    r=allg[i]; expect=[[s,k] for s in seeds for k in ar]
    assert r['arms']==expect and (w/f'g{i:02d}.pt').is_file()
    u=np.asarray(r['incoming'])
    assert np.isfinite(u).all() and np.isfinite(read(r)).all()
    assert np.max(np.abs(u.sum(-1)-1))<1e-6
    prev=dist(read(allg[i-1]))
    ary=src[:,[0,1,0,1,0,0,1]] if i==1 else prev
    for j,k in enumerate(ar):
        if k.startswith('soft'):
            np.testing.assert_allclose(u[:,j],ary[:,j],atol=1e-7)
        if k.startswith('shuffle'):
            np.testing.assert_allclose(np.sort(u[:,j],axis=-1),np.sort(ary[:,j],axis=-1),atol=1e-7)
            np.testing.assert_allclose(u[:,j,np.arange(5),y],ary[:,j,np.arange(5),y],atol=1e-7)
        if k.startswith('replay'):
            np.testing.assert_allclose(u[:,j],src[:,int(k[-1]=='7')],atol=1e-7)
print(f'Verified {G} recursive packet edges, replay and shuffles across {n} paired seeds; every checkpoint exists.')
