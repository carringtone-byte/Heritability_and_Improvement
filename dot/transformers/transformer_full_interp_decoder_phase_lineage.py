"""Two extra matched generations to see whether a causal wrong-answer phase self-corrects."""
import json
import torch
import transformer_p31_sentence_decoder as M
from transformer_full_interp_decoder import OUT

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu';assert a.smoke or device=='cuda'
    torch.set_num_threads(2)
    c=dict(M.CFG,device=device,steps=8 if a.smoke else 3300)
    d=OUT/('phase_lineage_smoke' if a.smoke else 'phase_lineage');d.mkdir(exist_ok=True,parents=True)
    src=OUT/('channel_smoke' if a.smoke else 'channel_forks')
    certified={row['ck']:row['sha'] for row in json.loads((src/'results.json').read_text())}
    recap=[]
    for root,sp in (M.FRESH[:1] if a.smoke else M.FRESH):
        tr,va,_=M.split(M.P,sp,.85)
        X,Y=[x.to(device) for x in M.prompts(tr,M.TRAIN)]
        ax,ay=M.prompts(M.packetids(tr,c['anchor']),M.TRAIN,False);AX,AY=ax.to(device),ay.to(device)
        vd=M.devsets(va);vx,vy=vd['new']
        for k in M.G:
            h=pow(k,-1,M.P)
            for arm in ('analytic_matched','counterfactual_phase'):
                shift=0 if arm=='analytic_matched' else h
                prev=src/f'{root}_k{k}_{arm}.pt'
                assert M.sha(prev)==certified[prev.name]
                for g in (11,12):
                    seed=root+149273*g
                    st=torch.load(prev,map_location='cpu',weights_only=True)
                    pkt,mode=M.psource(st['sender'],ay,'transport',seed+271)
                    # No forced mode correction after G10. Any mode switch remains in the results.
                    dest=d/f'{root}_k{k}_G{g}_{arm}.pt'
                    if dest.exists():n=torch.load(dest,map_location='cpu',weights_only=True)
                    else:
                        n=M.fit(c,dest,seed,mode,X,Y,AX,AY,vd,pkt.to(device),False,mode)
                        n.update(source_sha=M.sha(prev),source_mode=mode,g=g)
                        M.savept(dest,n)
                    assert (n['source_sha'],n['source_mode'],n['steps'])==(M.sha(prev),mode,c['steps'])
                    model=M.Decoder(c['width']);model.load_state_dict(n['model']);model.eval()
                    with torch.inference_mode():
                        z=model(vx);pred=z.argmax(-1); rr=z[:,2:2+M.P]
                        cf=float((pred==(vy+shift)%M.P+2).float().mean())
                        cv=torch.fft.rfft(rr,dim=-1)[:,k]*torch.exp(2j*torch.pi*k*vy/M.P)
                        ph=float(cv.mean().angle())
                        prior=torch.fft.rfft(pkt)
                    recap.append(dict(root=root,k=k,g=g,arm=arm,shift=shift,rec_mode=mode,pkt_phase=float(prior[k].angle()),val_phase=ph,
                        accuracy=n['history'][-1][1]['new']['acc'],foil_accuracy=cf,seconds=n['seconds'],ck=dest.name,sha=M.sha(dest),source_sha=n['source_sha']))
                    M.savejson(d/'results.json',recap)
                    print(root,k,g,arm,round(recap[-1]['accuracy'],3),round(cf,3),round(ph,3),flush=True)
                    prev=dest
if __name__=='__main__':main()

