"""What information actually has to come from a parent? Matched G10 development forks."""
import json,math
from pathlib import Path
import torch
import transformer_p31_sentence_decoder as M
from transformer_full_interp_decoder import OUT

MODES=('analytic_matched','parent_coherent_phase','counterfactual_phase','other_parent','guide_only_other')
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    assert device=='cuda' or a.smoke
    c=dict(M.CFG,device=device,steps=8 if a.smoke else 3300)
    out=OUT/('channel_smoke' if a.smoke else 'channel_forks');out.mkdir(parents=True,exist_ok=True)
    au=json.loads((M.BASE/'audit.json').read_text())['hashes']
    results=[]
    def load(p):
        sha=M.sha(p);assert sha==au[p.relative_to(M.BASE).as_posix()]
        return torch.load(p,weights_only=True,map_location='cpu'),sha
    for root,sp in (M.FRESH[:1] if a.smoke else M.FRESH):
        tr,va,_=M.split(M.P,sp,.85)
        X,Y=[x.to(device) for x in M.prompts(tr,M.TRAIN)]
        ax,ay=M.prompts(M.packetids(tr,c['anchor']),M.TRAIN,False);AX,AY=ax.to(device),ay.to(device);vd=M.devsets(va)
        for k in M.G:
            q=M.BASE/str(root)
            parent,ps=load(q/f'G09_k{k}_transport.pt')
            other,os=load(q/f'G09_k{8-k}_transport.pt')
            ref,rs=load(q/f'G10_k{k}_transport.pt')
            seed=ref['seed']
            pkt,g=M.psource(parent['sender'],ay,'transport',seed+271)
            op,og=M.psource(other['sender'],ay,'transport',seed+271)
            assert torch.equal(pkt,ref['target']) and g==k and og==8-k
            h=pow(k,-1,M.P)
            theta=2*math.pi*k*torch.arange(M.P)/M.P
            analytic=theta.cos()*5
            # Extract only the parent phase; remove any residual numerical spectrum.
            comp=torch.fft.rfft(pkt)
            parent_phase=float(comp[k].angle())
            phase=5*(theta+parent_phase).cos()
            spec=abs(comp[k])**2/(abs(comp[1:])**2).sum()
            for variant,(target,guide,shift,ss) in dict(analytic_matched=(analytic,k,0,None),parent_coherent_phase=(phase,k,0,ps),
                counterfactual_phase=(pkt.roll(h),k,h,ps),other_parent=(op,og,0,os),
                guide_only_other=(None,og,0,os)).items():
                dest=out/f'{root}_k{k}_{variant}.pt'
                if dest.exists():r=torch.load(dest,weights_only=True,map_location='cpu')
                else:
                    r=M.fit(c,dest,seed,guide,X,Y,AX,AY,vd,target.to(device) if target is not None else None,False,guide)
                    r.update(source_sha=ss,variant=variant,reference_sha=rs)
                    M.savept(dest,r)
                assert (r['source_sha'],r['variant'],r['steps'])==(ss,variant,c['steps'])
                model=M.Decoder(c['width']);model.load_state_dict(r['model']);model.eval()
                with torch.inference_mode():
                    zz=model(vd['new'][0]);vy=vd['new'][1]
                    z=zz[:,2:M.P+2];idx=zz.argmax(-1)
                    tmp=M.strengths(z,vy)
                    s=dict(root=root,k=k,variant=variant,guide=guide,ck=dest.name,sha=M.sha(dest),seconds=r['seconds'],
                         native=r['history'][-1][1]['new'],ref=ref['history'][-1][1]['new'],
                         delivered_dominant=int(tmp.argmax())+1,shift=shift,counterfactual_accuracy=float((idx==(vy+shift)%M.P+2).float().mean()),
                         packet_rmse_from_analytic=float((pkt-analytic).square().mean().sqrt()),packet_phase_rad=parent_phase,packet_mode_fraction=float(spec))
                results.append(s);M.savejson(out/'results.json',results)
                print(root,k,variant,round(s['native']['acc'],3),round(s['counterfactual_accuracy'],3),s['native']['strong'],round(s['seconds'],1),flush=True)
if __name__=='__main__':main()

