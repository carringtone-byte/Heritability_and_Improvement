"""Closed-form oracle capacity and founder geometry at each studied scale."""
import json, math
from pathlib import Path
import numpy as np
R=[]
for p in (31,61,127,251,499,997):
    t=np.arange(p,dtype=np.float64)*(2*math.pi/p)
    # z=2*Σ E[a,j]E[b,j]U[j,c]. Cosines and sines only; features 0..2.
    for k in (1,7):
        c,s=np.cos(k*t),np.sin(k*t)
        E=np.stack([c,s,c+s],axis=-1)
        U=np.stack([(c-s)/2,(-c-s)/2,s/2],axis=0)
        rng=np.random.default_rng(4003+p*53)
        x=rng.integers(p,size=(4096,2))
        direct=2*(E[x[:,0]]*E[x[:,1]])@U
        y=x.sum(-1)%p
        expected=np.cos(2*math.pi*k*(y[:,None]-np.arange(p))/p)
        assert np.max(np.abs(direct-expected))<1e-11 and np.array_equal(direct.argmax(-1),y)
    q=np.exp(2.5*(np.cos(t)-1))
    q/=q.sum()
    h=-(q*np.log(q)).sum()
    margin=2.5*(1-math.cos(2*math.pi/p))
    R.append(dict(p=p,oracle_accuracy=1,features=3,teacher_right=float(q[0]),relative_entropy=float(math.log(p)-h),
                  holder_moment_1=float(np.dot(q,np.cos(t))),adjacent_logit_margin=margin,margin_times_p_squared=margin*p*p))
(Path(__file__).parent/'oracle.json').write_text(json.dumps(R,indent=2),encoding='utf8')
for r in R:print(r)

