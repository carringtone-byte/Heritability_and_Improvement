"""Phase-map topology on synthetic perturbations of original validation inputs, not test scoring."""
import hashlib,json,math,time
from pathlib import Path
import torch
from transformer_p31_sentence_decoder import BASE,P,FRESH,G,ARMS,TRAIN,NEW,Decoder,basis,split
from transformer_full_interp_decoder import OUT,val_input,get_qkv,routes,mapped,tail,decomp
N=64
PATHS={'A':(1,0),'B':(0,1),'cancel':(1,-1),'double':(1,1)}
RSETS=((1.,1.),(.5,2.),(2.,.5))
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    hashes=json.loads((BASE/'audit.json').read_text())['hashes']
    theta=2*math.pi*torch.arange(N)/N
    with (OUT/'decoder_winding.jsonl').open('x') as f:
        for root,sp in FRESH:
            _,va,_=split(P,sp,.85)
            for k in G:
                for g in (0,1,5,10):
                    for arm in (('founder',) if g==0 else ARMS):
                        p=BASE/str(root)/(f'G{g:02}_k{k}.pt' if g==0 else f'G{g:02}_k{k}_{arm}.pt')
                        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.relative_to(BASE).as_posix()]
                        ck=torch.load(p,map_location='cpu',weights_only=True)
                        m=Decoder(64);m.load_state_dict(ck['model']);m.eval()
                        for tmp in (TRAIN[0],*NEW):
                            x,a,b,pa,pb=val_input(va,tmp)
                            seed=torch.Generator().manual_seed(5101+root)
                            ix=torch.randperm(len(x),generator=seed)[:32]
                            x,a,b=x[ix],a[ix],b[ix]
                            e=m.emb(x);q,kk,v=get_qkv(m,e);w=routes(q,kk)
                            true=m(x)
                            cz=torch.fft.rfft(true[:,2:P+2],dim=-1)[:,k]
                            native_cz=cz*torch.exp(2j*torch.pi*k*(a+b)/P)
                            E=m.emb.weight[2:2+P]
                            cos_sin=basis(k,E)
                            # Verify basis orientation; use explicit Fourier coordinates.
                            omega=2*math.pi*k*torch.arange(P)/P
                            t0=torch.stack((omega.cos(),omega.sin()),-1)*(2/P)**.5
                            assert torch.allclose(t0@t0.T,cos_sin@cos_sin.T,atol=1e-6)
                            coeff=t0.T@E
                            L=len(x); seq=x.shape[1]
                            ebase=e[None].expand(N,-1,-1,-1)
                            wfixed=w[None].expand(N,-1,-1,-1,-1).flatten(0,1)
                            for nm,(u,vv) in PATHS.items():
                                for ra,rb in (RSETS if nm in ('A','cancel') and g==10 else RSETS[:1]):
                                    ep=ebase.clone()
                                    for j,t,n,r in ((pa,a,u,ra),(pb,b,vv,rb)):
                                        da=omega[t][None,:]+n*theta[:,None]
                                        pt=(torch.stack((da.cos(),da.sin()),-1)*(2/P)**.5)@coeff
                                        ep[:,:,j]+=r*pt-(t0[t]@coeff)[None]
                                    ep=ep.flatten(0,1)
                                    q1,k1,v1=get_qkv(m,ep);w1=routes(q1,k1)
                                    # Both branch pathways and attention routes are independently observable.
                                    zz={}
                                    zz['full']=tail(m,ep[:,-1]+mapped(m,(w1@v1).squeeze(-2)))
                                    zz['fixed_keys']=tail(m,ep[:,-1]+mapped(m,(wfixed@v1).squeeze(-2)))
                                    ds=decomp(m,ep,w1,v1,pa,pb)
                                    for key in ('bilin','r+relu','r+relu+sq_nonbilin'):
                                        zz[key]=m.out(ds[key])-(m.out.bias if key=='bilin' else 0)
                                    if (ra,rb)==(1.,1.):
                                        assert torch.allclose(zz['full'][:L],true,atol=.001,rtol=.001)
                                    for kind,z in zz.items():
                                        s=torch.fft.rfft(z[:,2:P+2],dim=-1)[:,k].view(N,L)
                                        increments=(s.roll(-1,0)*s.conj()).angle()
                                        winding=(increments.sum(0)/(2*math.pi)).round().to(torch.int)
                                        normalized=s.abs()/cz.abs().clamp_min(1e-6)[None]
                                        exact=s*torch.exp(1j*(u+vv)*theta[:,None])*torch.exp(2j*torch.pi*k*(a+b)[None,:]/P)
                                        err=exact.angle()
                                        ae=(err.abs()<math.pi/P).float()
                                        floor=normalized.min(0).values
                                        good=(winding==-(u+vv))&(floor>.1)
                                        count={str(j):int((winding==j).sum()) for j in winding.unique().tolist()}
                                        f.write(json.dumps(dict(root=root,k=k,g=g,arm=arm,template=tmp,wording='new' if tmp in NEW else 'seen',path=nm,radius_a=ra,radius_b=rb,branch=kind,n=L,angles=N,winding_counts=count,winding_match=float((winding==-(u+vv)).float().mean()),robust_winding=float(good.float().mean()),floor_median=float(floor.median()),angular_accuracy=float(ae.mean()),angular_error_rad=float(err.abs().mean()),normalized_rms=float(normalized.square().mean().sqrt())))+'\n')
                        f.flush()
                        if g==10:print(root,k,g,arm,flush=True)
if __name__=='__main__':run()

