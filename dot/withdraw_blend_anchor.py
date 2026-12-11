"""Fixed-recipe anchor withdrawal from each terminal dose (0/5/10/30/100)."""
import argparse,json
from pathlib import Path
import torch
from run_recipe_rsi import MOD,ARMS,KEYS,measure,optimize
from run_rsi_v4 import T,Batched,atomic

def run(p):
 d=json.loads((p/'design.json').read_text())
 G=torch.load(Path('blend_mech/checkpoints')/p.name/'g10.pt',weights_only=True,map_location='cpu')
 fd=json.loads((p/'g00.json').read_text())
 xx=torch.tensor(d['train'],device='cuda'); te=torch.tensor(d['test'],device='cuda')
 pool=torch.tensor(d['pool'],device='cuda')
 root={}
 for j,(s,k,r,arm) in enumerate(G['keys']):
    pct=int(arm[1:])
    if pct not in (0,5,10,30,100):continue
    idx=next(i for i,l in enumerate(d['labels']) if l==[s,k,'adaptive'])
    founder=torch.tensor(fd['teacher_logits'][idx//len(ARMS)],device='cuda')[G['packetix'][j]].div(T).softmax(-1)
    for mode in (['keep'] if pct==0 else ['keep','withdraw']):
       root[(s,k,r,pct,mode)]=(founder,G['outgoing'][j].to('cuda'),G['specs'][j],G['packetix'][j])
 out=[]
 for g in range(1,6):
    keys=[];seeds=[];specs=[];probs=[];sign=[]
    for key,(f,prior,sp,pk) in root.items():
      s,k,r,w,mode=key
      a=w/100. if mode=='keep' else 0.
      q=(1-a)*prior.div(T).softmax(-1)+a*f
      assert (q.sum(-1)-1).abs().max()<2e-6
      seeds.append(7018193+1793*s+4789*r+3889*g)
      keys.append(key);specs.append(sp);probs.append(q); sign.append(1 if k==1 else -1)
    m=Batched(MOD,seeds,'cuda','bilinear')
    optimize(m,seeds,specs,torch.stack(probs),xx,d['steps'],torch.device('cuda'))
    scores=measure(m,te,torch.tensor(sign,device='cuda'))
    with torch.no_grad(): pred=m(pool)
    for j,key in enumerate(keys):
       f,_,sp,pk=root[key]
       root[key]=(f,pred[j,pk].clone(),sp,pk)
       s,k,r,w,mode=key
       out.append(dict(seed=s,k=k,restart=r,original_dose=w,arm=mode,g=g,**dict(zip(KEYS,scores[j]))))
 atomic(Path('blend_mech')/f'{p.name}_withdrawal.json',dict(rows=out))
 print(p.name,'completed paired anchor withdrawal',len(out),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('run',type=Path);p=a.parse_args();torch.set_num_threads(2);run(p.run)
