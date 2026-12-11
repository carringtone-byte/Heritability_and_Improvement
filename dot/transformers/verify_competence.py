"""Verify the saved neural student readouts from the underlying weights."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from student import evalmod
from competence_bank import task,REC
from competence_updater import save
D=Path(__file__).resolve().parent
def verify(p):
 folder=D/'bank'/'competence';manifest=[];count=0;worst=0.
 torch.backends.cuda.matmul.allow_tf32=False
 dev=torch.device('cuda')
 for part in ('train','adapt','test'):
  f=folder/f'{part}_{p}.json';bank=json.loads(f.read_bytes())
  for q in folder.glob(f'{part}_{p}_*.pt'):
   s=torch.load(q,map_location='cpu',weights_only=True);assert s['recipes']==REC
   for i,seed in enumerate(s['task_seeds']):
    j=next(j for j in range(12) if task(p,part,j,dev)['seed']==seed)
    t=task(p,part,j,dev);row=next(r for r in bank['rows'] if r['seed']==seed)
    for h in row['history']:
     ck=next(c for c in s['checkpoints'] if c['step']==h['step'])
     z=slice(i*len(REC),(i+1)*len(REC))
     class V:
      def __call__(self,XY,E=None):
       Z=self.E if E is None else E
       A=torch.arange(len(Z),device=dev)[:,None]
       return 2*(Z[A,XY[:,:,0]]*Z[A,XY[:,:,1]])@self.U
     v=V();v.E=ck['E'][z].to(dev);v.U=ck['U'][z].to(dev)
     a=evalmod(v,t['test'][None].expand(len(REC),-1,-1),p,True)[:,:4]
     if t['mode']!=1:a[:,2:4]*=-1.
     err=np.max(np.abs(a-np.asarray(h['score'])))
     assert err<=1e-6,(q,seed,h['step'],err)
     worst=max(worst,err);count+=len(REC)
   with q.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
   manifest.append(dict(path=q.name,sha256=digest))
 assert count==1728 and len(manifest)>=18
 save(D/'results'/f'competence_verified_{p}.json',dict(p=p,readout_weight_states=count,max_delta=worst,manifest=manifest))
 print(p,count,worst,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mods',type=int,nargs='+')
 for p in ap.parse_args().mods:verify(p)

