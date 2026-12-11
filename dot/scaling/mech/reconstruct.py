"""Reconstruct every measured checkpoint without modifying any original scaling artifact."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from run_scale import P,SEEDS

OUT=Path(__file__).resolve().parent
CP=OUT/'checkpoints'
RP=OUT/'replayed_metrics'
CP.mkdir(exist_ok=True)
RP.mkdir(exist_ok=True)

def snapshot(kind,p,t,model,labels,**fields):
    dst=CP/f'{kind}_{p}_{t:05d}.pt'
    cache={'kind':kind,'modulus':p,'step':t,'E':model.E.detach().cpu(),'U':model.U.detach().cpu(),'labels':labels,
           **{k:v.detach().cpu() for k,v in fields.items()}}
    tmp=dst.with_suffix('.tmp')
    torch.save(cache,tmp)
    tmp.replace(dst)

def compare(kind,p):
    fn=f'{kind}_{p}.json'
    a,b=[json.loads((r/fn).read_text(encoding='utf8')) for r in (BASE,RP)]
    maxima={}
    assert len(a['rows'])==len(b['rows'])
    for x,y in zip(a['rows'],b['rows']):
        assert set(x)==set(y)
        for k,v in x.items():
            if isinstance(v,float):
                maxima[k]=max(maxima.get(k,0.),abs(v-y[k]))
            else:assert v==y[k],(kind,p,k,v,y[k])
    assert max(maxima.values())<=1e-6,(kind,p,maxima)
    for key in ('metadata','completed_gene','complete','mod','p','unique'):
        assert a.get(key)==b.get(key),(fn,key)
    (RP/f'verification_{kind}_{p}.json').write_text(json.dumps({'rows':len(a['rows']),'max_abs_diff':maxima},indent=2),encoding='utf8')
    print('Replay validated',kind,p,maxima,flush=True)
def take_data(p,t,m,lab):
    snapshot('data',p,t,m,[[SEEDS[s],i] for s,i in lab])
def at_once(code,before,after):
    assert code.count(before)==1,before
    return code.replace(before,after)
def module(file,changes):
    src=(BASE/file).read_text(encoding='utf-8-sig')
    for a,b in changes:src=at_once(src,a,b)
    scope={'__file__':str(BASE/file),'__name__':'scale_replay','snapshot':snapshot,'take_data':take_data}
    exec(compile(src,str(BASE/file),'exec'),scope)
    orig=scope['save']
    if file=='run_scale.py':
        scope['OUT']=RP
    else:
        def save_file(f,x):
            p=RP/f
            tmp=p.with_suffix('.tmp')
            tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
            tmp.replace(p)
        scope['save']=save_file
    return scope
mod=module('run_scale.py',[
    ('ck={k:lambda m:evalmod(m,ite,p) for k in CHECK}', 'ck={k:lambda m,k=k:(take_data(p,k,m,labels),evalmod(m,ite,p))[1] for k in CHECK}'),
    ('pin,pout=pin.cpu().numpy(),pout.cpu().numpy()',
     'snapshot("lineage",p,g,m,[[SEEDS[s],a] for s,a in labels],packet=q,outgoing=prev)\n            pin,pout=pin.cpu().numpy(),pout.cpu().numpy()')])
extend=module('run_extend.py',[
    ('a=diagnostic(m,te,p)','snapshot("extend",p,t,m,[[s,"hard"] for s in SEEDS])\n            a=diagnostic(m,te,p)')])
duration=module('run_duration.py',[
    ('vals=evalmod(m,te[ss],p,True)','snapshot("duration",p,t,m,[[SEEDS[s],a] for s,a in arms],packet=q)\n            vals=evalmod(m,te[ss],p,True)')])
a=argparse.ArgumentParser()
a.add_argument('--kind',nargs='+',choices=('data','lineage','extend','duration'),default=('lineage','data','duration','extend'))
a.add_argument('--mod',nargs='+',type=int,default=P)
args=a.parse_args()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
dev=torch.device('cuda')
for k in args.kind:
    for p in args.mod:
        if k in ('data','lineage'):mod['run'](p,dev,k)
        elif k=='extend':extend['run'](p,dev,4096 if p<=251 else 32768)
        else:duration['run'](p,dev)
        compare(k,p)

