"""Short, matched optimizer-state forks, for post-hoc diagnosis only."""
import torch
from torch.nn import functional as F
from transformer_p31_g10_interp import OUT
from transformer_p31_packet_g10 import ROOT, MODES, read, load, path, stats, split, label, design, P, T, digest, model_from
from transformer_e1 import savejson, shuffle
from transformer_calibration import ArithmeticTransformer

def mix(conf_from,shape_from,y):
    r=torch.arange(len(y),device=y.device)
    c=conf_from[r,y]
    q=shape_from.clone(); q[r,y]=0
    q=q/q.sum(1,keepdim=True)*(1-c[:,None])
    q[r,y]=c
    assert torch.allclose(q.sum(1),torch.ones_like(c),atol=2e-6)
    return q

def run():
    torch.set_num_threads(2)
    c=read(ROOT/'manifest.json'); audit=read(ROOT/'audit.json')['hashes']; out=[]
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    def checked(f):
        assert digest(f)==audit[f.relative_to(ROOT).as_posix()]
        return load(f,dev)
    for root,sp in c['roots']:
        d=ROOT/str(root);tr,va,_=split(P,sp,c['frac']);ids=design(tr)
        tr,va=tr.to(dev),va.to(dev);y=label(tr,P); yp=y[ids]
        for g in (2,10):
            for k in MODES:
                founder=checked(path(d,f'founder{k}',c['founder_steps']))['packet']
                pref=checked(path(d,f'g{g:02d}_k{k}_early_live_p',3600))
                live=pref['incoming']; assert live.shape==founder.shape
                fsh=shuffle(founder,yp,root+g*173+k)
                arms=dict(off=None,live=live,shape_only=mix(live,founder,yp),mass_only=mix(founder,live,yp),
                          founder=founder,founder_shuffle=fsh)
                initial=pref['dev'][str(k)]
                for arm,target in arms.items():
                    m=ArithmeticTransformer(P,c['width'],4,'relu').to(dev)
                    m.load_state_dict(pref['model'])
                    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['wd'],fused=(dev=='cuda'))
                    opt.load_state_dict(pref['optimizer'])
                    checkpoints={'0':initial}
                    for t in range(1,301):
                        opt.zero_grad(set_to_none=True); z=m(tr); loss=F.cross_entropy(z,y)
                        if target is not None:
                            loss-=c['dose']*T*T*(target*(z[ids]/T).log_softmax(-1)).sum(-1).mean()
                        loss.backward(); opt.step()
                        if t in (30,100,300):checkpoints[str(t)]=stats(m,va,k)
                    out.append(dict(root=root,g=g,k=k,arm=arm,steps=checkpoints))
            print(root,g,dev,flush=True)
        OUT.mkdir(exist_ok=True)
        savejson(OUT/'forks.json',dict(complete=len(out)==120,rows=out))
if __name__=='__main__':run()

