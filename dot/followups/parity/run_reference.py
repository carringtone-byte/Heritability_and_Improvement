"""Exploratory zero-carrier reference; same initializations and training, founder uniform wrong mass."""
import json
import torch
import torch.nn.functional as F
import numpy as np
from run_parity import (HERE, SPLITS, SEEDS, LR_INDEX, WD_INDEX, STEPS, TRUE,
                        T, MOD, atomic, split, distinct_packet, Batched, optimize, readouts)
def run(d):
    dev=torch.device('cuda')
    pool,train,_,test=split(d)
    rank={tuple(a):i for i,a in enumerate(train)}
    choices=[distinct_packet(pool,np.random.default_rng(d+s*10007).permutation(len(pool))) for s in SEEDS]
    px=torch.as_tensor(np.array([pool[list(t)] for t in choices]),device=dev)
    tr,te = [torch.as_tensor(a,device=dev) for a in (train,test)]
    spec=[(LR_INDEX,WD_INDEX,[rank[tuple(pool[h])] for h in c]) for c in choices]
    y=px.sum(-1)%MOD
    founder=torch.full((len(SEEDS),5,MOD),(1-TRUE)/(MOD-1),device=dev).masked_fill(F.one_hot(y,MOD).bool(),TRUE)
    v=founder
    rows={}
    for g in range(1,11):
        key=[781391001+d*373+s*47991+g*6209 for s in SEEDS]
        m=Batched(MOD,key,dev,'bilinear')
        optimize(m,key,spec,v,tr,STEPS,dev)
        v,met=readouts(m,te,px,dev)
        rows[g]=met.tolist()
    atomic(HERE/f'ref_{d}.json',rows)
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    for q in SPLITS: run(q)
