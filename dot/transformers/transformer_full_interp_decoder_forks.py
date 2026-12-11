"""Matched developmental causal stress test; never scores the original test split."""
import contextlib,hashlib,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
import transformer_p31_sentence_decoder as org
from transformer_full_interp_decoder import OUT

MODES=('native_replay','flat_numeric','relu_only','flat_numeric_relu_only','label_only')
class Lesioned(org.Decoder):
    def __init__(self,w,mode):
        super().__init__(w)
        self.mode=mode
    def latent(self,x,E=None,last=True):
        if self.mode in ('native_replay','label_only'):return super().latent(x,E,last)
        assert last
        e=self.emb(x) if E is None else F.embedding(x,E)
        q,k,v=self.qkv(e).view(len(x),e.shape[1],3,self.h,self.w//self.h).permute(2,0,3,1,4)
        idx=(x!=0).sum(1)-1; ib=torch.arange(len(x),device=x.device)
        if self.mode.startswith('flat'):
            mask=((x>=2)&(x<2+org.P)).to(e.dtype)
            # Same attention values, same output projection; routing ignores operand
            # magnitudes and direction, but has the numeral-token mask.
            z=(v*mask[:,None,:,None]).sum(2)/mask.sum(-1)[:,None,None]
        else:
            qq=q[ib,:,idx,:].unsqueeze(2)
            z=F.scaled_dot_product_attention(qq,k,v,(x!=0)[:,None,None,:]).squeeze(2)
        r=e[ib,idx]+self.o(z.flatten(1))
        a,b=self.a(r).chunk(2,-1)
        zz=torch.zeros_like(b) if 'relu_only' in self.mode else b.square()
        return r+self.b(torch.cat((a.relu(),zz),-1))

def model_maker(mode):
    def mk(c,seed):
        torch.manual_seed(seed)
        return Lesioned(c['width'],mode).to(c['device'])
    return mk

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');arg=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if not arg.smoke and device!='cuda':raise RuntimeError('no GPU; not launching full 50-fit replay')
    torch.set_num_threads(2)
    steps=8 if arg.smoke else 3300
    out=OUT/('fork_smoke' if arg.smoke else 'forks');out.mkdir(parents=True,exist_ok=True)
    c=dict(org.CFG,device=device,steps=steps)
    keys=org.FRESH[:1] if arg.smoke else org.FRESH
    ak=json.loads((org.BASE/'audit.json').read_text())['hashes']
    recap=[]
    for root,sp in keys:
        tr,va,_=org.split(org.P,sp,.85)
        X,Y=[x.to(device) for x in org.prompts(tr,org.TRAIN)];vd=org.devsets(va)
        ax,ay=org.prompts(org.packetids(tr,c['anchor']),org.TRAIN,False);AX,AY=ax.to(device),ay.to(device)
        for k in org.G:
            suffix=f'{root}_k{k}'
            folder=org.BASE/str(root);source=folder/f'G09_k{k}_transport.pt'
            target=folder/f'G10_k{k}_transport.pt'
            for a in (source,target):assert org.sha(a)==ak[a.relative_to(org.BASE).as_posix()]
            prev=torch.load(source,map_location='cpu',weights_only=True)
            ref=torch.load(target,map_location='cpu',weights_only=True)
            pkt,guide=org.psource(prev['sender'],ay,'transport',ref['seed']+271)
            assert torch.equal(pkt,ref['target']) and guide==ref['source_mode']
            for mode in MODES:
                ck=out/f'{suffix}_{mode}.pt'
                org.mk=model_maker(mode)
                if ck.exists():o=torch.load(ck,map_location='cpu',weights_only=True)
                else:
                    o=org.fit(c,ck,ref['seed'],k,X,Y,AX,AY,vd,pkt.to(device) if mode!='label_only' else None,False,guide)
                    o['source_sha']=org.sha(source);o['mode']=mode;o['ref_sha']=org.sha(target)
                    org.savept(ck,o)
                assert o['source_sha']==org.sha(source) and o['steps']==steps
                vr=o['history'][-1][1]['new']
                refv=ref['history'][-1][1]['new']
                d=dict(root=root,k=k,mode=mode,score=vr,reference=refv,ck=ck.name,sha=org.sha(ck),seconds=o['seconds'])
                if mode=='native_replay' and not arg.smoke:
                    d['original_packet_maxdiff']=float((o['sender']-ref['sender']).abs().max())
                recap.append(d);org.savejson(out/'results.json',recap)
                print(root,k,mode,round(o['seconds'],1),round(vr['acc'],3),round(vr['lex_shift'],3),vr['strong'],flush=True)
if __name__=='__main__':main()

