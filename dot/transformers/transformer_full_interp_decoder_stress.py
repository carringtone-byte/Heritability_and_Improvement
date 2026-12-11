"""Post-audit tests: same-mode/cross-mode transplant and phase calibration, validation only."""
import json,itertools,math,hashlib
from pathlib import Path
import torch
import numpy as np
from transformer_full_interp_decoder import val_input,get_qkv,routes,mapped,tail,folder_iter,metric
from transformer_p31_sentence_decoder import BASE,FRESH,G,ARMS,TRAIN,NEW,Decoder,P,basis,split,prompts
OUT=Path(__file__).resolve().parent/'transformer_runs'/'transformer_full_interp'/'decoder'

def load(path,audit):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==audit[path.relative_to(BASE).as_posix()]
    ck=torch.load(path,weights_only=True,map_location='cpu')
    m=Decoder(64);m.load_state_dict(ck['model']);m.eval()
    return m,ck

def stats(z,y):return metric(z,y)['acc']

def row_phase(z,y,k):
    u=z[:,2:P+2]
    f=torch.fft.rfft(u,dim=-1)[:,k]
    return f*torch.exp(2j*torch.pi*k*y/P)
def rotate(part,phi,k):
    ft=torch.fft.rfft(part,dim=-1)
    ft[:,k]*=torch.exp(1j*phi)
    return torch.fft.irfft(ft,n=P,dim=-1)

@torch.inference_mode()
def audit():
    torch.set_num_threads(2)
    aud=json.loads((BASE/'audit.json').read_text())['hashes']
    with (OUT/'decoder_stress.jsonl').open('x') as f:
        for root,sp,k,g,arm,path in folder_iter():
            if g not in (0,1,5,10):continue
            m,ck=load(path,aud);tr,va,_=split(P,sp,.85)
            X,Y=prompts(tr,TRAIN,False);zt=m(X)
            zc=zt[:,2:P+2].mean(0);ph=row_phase(zt,Y,k).mean().angle()
            B=basis(k,m.emb.weight)
            n=m.emb.weight[2:P+2];ep=B@(B.T@n)
            # Which same-/alternate-mode founder can supply numeral representations?
            pths={'same_founder':BASE/str(root)/f'G00_k{k}.pt','other_founder':BASE/str(root)/f'G00_k{8-k}.pt'}
            if g:
                pths['immediate']=BASE/str(root)/(f'G{g-1:02}_k{k}_{arm}.pt' if g>1 else f'G00_k{k}.pt')
            donor={}
            for name,dp in pths.items():
                dm,dc=load(dp,aud);dn=dm.emb.weight[2:P+2]
                Q=basis((8-k) if name=='other_founder' else k,dn)
                dp=Q@(Q.T@dn)
                # A learned orthogonal latent alignment uses a fixed set of 16 numeral
                # identities, never validation answers. It cannot change frequency over word ID.
                ids=torch.arange(0,P,2)
                u,s,v=torch.linalg.svd(dp[ids].T@ep[ids],full_matrices=False)
                emap=dp@(u@v);scale=ep[ids].norm()/emap[ids].norm().clamp_min(1e-7)
                donor[name]=emap*scale
            for temp in (*TRAIN,*NEW):
                x,a,b,pa,pb=val_input(va,temp);y=(a+b)%P;z=m(x);e=m.emb(x)
                q,ky,v=get_qkv(m,e);w=routes(q,ky)
                eclean=z[:,2:P+2];part=(eclean@B)@B.T;part0=part-(zc@B)@B.T
                phcorr=rotate(part,-ph,k)
                def comb(u):return torch.cat((z[:,:2],u,z[:,P+2:]),-1)
                pv=row_phase(z,y,k)
                d={'native':stats(z,y),'native_numeric':float((eclean.argmax(-1)==y).float().mean()),
                    'target_numeric':float((part.argmax(-1)==y).float().mean()),
                    'target_full':stats(comb(part),y),
                    'target_plus_native_constant':stats(comb(part+eclean.mean(-1,keepdim=True)),y),
                    'phase_aligned_native':stats(comb(eclean-part+phcorr),y),
                    'calibrate_aligned_phase_target':stats(comb(phcorr+eclean.mean(-1,keepdim=True)),y),
                    'remove_train_class_prior':stats(comb(eclean-zc+zc.mean()),y),
                    'target_no_prior':stats(comb(part0+eclean.mean(-1,keepdim=True)),y),
                    'phase_coherence':float(pv.mean().abs()/pv.abs().mean().clamp_min(1e-8)),
                    'angle_bias_train':float(ph),'angle_bias_val':float(pv.mean().angle())}
                f.write(json.dumps(dict(root=root,k=k,g=g,arm=arm,template=temp,wording='new' if temp in NEW else 'seen',family='phase_calibration',**d))+'\n')
                ev=lambda ww,vv:tail(m,e[:,-1]+mapped(m,(ww@vv).squeeze(-2)))
                for t in (.1,.25,.5,1.,2.,4.,10.):
                    for ds in ('reciprocal','same'):
                        for edit in ('native_keys','fixed_keys'):
                            ee=e.clone();ee[:,pa]+=(t-1)*ep[a];ee[:,pb]+=((1/t if ds=='reciprocal' else t)-1)*ep[b]
                            uq,uk,uv=get_qkv(m,ee)
                            zout=ev(w if edit=='fixed_keys' else routes(uq,uk),uv)
                            rr=row_phase(zout,y,k)
                            f.write(json.dumps(dict(root=root,k=k,g=g,arm=arm,template=temp,wording='new' if temp in NEW else 'seen',family='radius',dose=t,condition=ds,edit=edit,acc=stats(zout,y),amp=float(rr.abs().mean()),phase_coh=float(rr.mean().abs()/rr.abs().mean().clamp_min(1e-8)),
                                baseline_amp=float(pv.abs().mean())))+'\n')
                for name,d in donor.items():
                    for j in (0,1,3):
                        h=(j*pow(k,-1,P))%P
                        for place in ('A','B','both'):
                            ee=e.clone()
                            if place!='B':ee[:,pa]+=d[(a+h)%P]-ep[a]
                            if place!='A':ee[:,pb]+=d[(b+h)%P]-ep[b]
                            uq,uk,uv=get_qkv(m,ee)
                            ll=(y+h*(2 if place=='both' else 1))%P
                            zz=ev(routes(uq,uk),uv)
                            f.write(json.dumps(dict(root=root,k=k,g=g,arm=arm,template=temp,wording='new' if temp in NEW else 'seen',family='transplant',donor=name,place=place,bin=j,acc=stats(zz,ll)))+'\n')
            f.flush()
            print(root,k,g,arm,flush=True)
if __name__=='__main__':audit()

