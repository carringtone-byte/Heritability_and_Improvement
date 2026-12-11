"""Learn a readout correction from training packet targets and test on validation only."""
import json,math,hashlib
import torch
import pandas as pd
from transformer_p31_sentence_decoder import P,BASE,FRESH,G,NEW,TRAIN,Decoder,split,packetids,prompts,basis
from transformer_full_interp_decoder import OUT,val_input,get_qkv,routes,mapped,tail
def main():
    torch.set_num_threads(2)
    cf=OUT/'channel_forks';lf=OUT/'phase_lineage'
    rs=pd.read_json(cf/'results.json');rp=pd.read_json(lf/'results.json')
    assert len(rs)==50 and len(rp)==40
    res=[]
    for root,sp in FRESH:
        tr,va,_=split(P,sp,.85);xp,yp=prompts(packetids(tr,2*P),TRAIN,False)
        for k in G:
            for g in (10,11,12):
                for a in ('analytic_matched','counterfactual_phase'):
                    row=(rs[(rs.root==root)&(rs.k==k)&(rs.variant==a)].iloc[0] if g==10 else rp[(rp.root==root)&(rp.k==k)&(rp.g==g)&(rp.arm==a)].iloc[0])
                    pt=(cf if g==10 else lf)/row.ck
                    assert hashlib.sha256(pt.read_bytes()).hexdigest()==row.sha
                    ck=torch.load(pt,weights_only=True,map_location='cpu')
                    m=Decoder(64);m.load_state_dict(ck['model']);m.eval()
                    H=basis(k,m.emb.weight)
                    z=m(xp)[:,2:P+2]
                    coh=(torch.fft.rfft(z)[:,k]*torch.exp(2j*torch.pi*k*yp/P)).mean()
                    steps=int(round(float(-coh.angle())*P/(2*math.pi)))
                    est=(steps*pow(k,-1,P))%P
                    tgt=0 if a=='analytic_matched' else pow(k,-1,P)
                    for tmp in NEW:
                        x,aa,bb,pa,pb=val_input(va,tmp);y=(aa+bb)%P
                        def acc(z):return float((z.argmax(-1)==y+2).float().mean())
                        e=m.emb(x);z=m(x);u=z[:,2:P+2];v=(u@H)@H.T
                        def out_shift(d):return torch.cat((z[:,:2],u-v+v.roll(-d,-1),z[:,P+2:]),-1)
                        def input_shift(d):
                            eb=e.clone();E=m.emb.weight[2:P+2];eh=H@(H.T@E)
                            eb[:,pa]+=eh[(aa-d)%P]-eh[aa]
                            q,ky,xv=get_qkv(m,eb)
                            return tail(m,eb[:,-1]+mapped(m,(routes(q,ky)@xv).squeeze(-2)))
                        vals=dict(native=acc(z),estimated_output=acc(out_shift(est)),estimated_input_A=acc(input_shift(est)),
                              known_output=acc(out_shift(tgt)),known_input_A=acc(input_shift(tgt)),reverse_control_output=acc(out_shift(-est)))
                        res.append(dict(root=root,k=k,g=g,arm=a,template=tmp,n=len(y),est=est,tgt=tgt,**vals))
    n=pd.DataFrame(res);assert len(n)==120
    n.to_csv(OUT/'decoder_phase_repair.csv',index=False)
    print(n.groupby(['arm','g'])[['native','estimated_output','estimated_input_A','known_output','known_input_A','reverse_control_output']].mean().round(4))
if __name__=='__main__':
    with torch.inference_mode():main()

