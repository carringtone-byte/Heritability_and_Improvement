"""How tiny non-target triads resolve the exact rank at G10."""
from pathlib import Path
import numpy as np, json
D=Path(__file__).resolve().parent
def rank(x):return int(1+(x[1:]>x[0]).sum())
def run(p):
    raw=json.loads((D/f'live_{p}.json').read_text(encoding='utf8'))
    out=[]
    for a in raw['rows']:
        if a['step']!=10:continue
        k=int(a['arm'][-1]);coef=np.array(a['coeff'],dtype=np.float64)
        coef=coef[:,0]+1j*coef[:,1]
        c=np.arange(p)
        z=np.fft.ifft(coef).real*p
        t=2*np.real(coef[k]*np.exp(2j*np.pi*k*c/p))
        u=z-t
        j=int(np.argmax(t[1:])+1)
        energy=abs(coef[1:(p+1)//2])**2
        fr=np.argsort(-energy)+1
        # Force intended mode present first, then strongest complementary modes.
        target=min(k,p-k)
        fr=[target]+[int(v) for v in fr if v!=target]
        exact_order=[]
        for n in (1,2,4,8,16,32,64,128,256,512):
            m=min(n,len(fr))
            use=fr[:m]
            keep=np.zeros(p,complex)
            keep[use]=coef[use]
            keep[-np.array(use)]=coef[-np.array(use)]
            zz=np.fft.ifft(keep).real*p
            exact_order.append([m,rank(zz),float(zz[0]-zz[1:].max())])
            if m==len(fr):break
        out.append(dict(seed=a['seed'],arm=a['arm'],rank_target=rank(t),rank_remaining=rank(u),rank_all=rank(z),target_competitor=j,
                        target_margin=float(t[0]-t[j]),remaining_margin_at_target_competitor=float(u[0]-u[j]),
                        exact_margin_at_target_competitor=float(z[0]-z[j]),target_phase_bins=float(np.angle(coef[k])*p/(2*np.pi)),
                        complementary_share=float((abs(coef)**2).sum()-2*abs(coef[k])**2)/max((abs(coef)**2).sum(),1e-16),
                        top_mode_path=exact_order))
    (D/f'harmonic_{p}.json').write_text(json.dumps(out,indent=2),encoding='utf8')
for p in (31,61,127,251,499,997):run(p)

