"""Frozen scaling-study student/scorer (no imports from outside this branch)."""
import math
import torch
from torch import nn
import torch.nn.functional as F
D=48
T=2.

class M(nn.Module):
    def __init__(self,p,seeds,dev):
        super().__init__()
        E=[];U=[]
        for s in seeds:
            g=torch.Generator().manual_seed(s)
            E.append(torch.randn(p,D,generator=g)*.4)
            U.append(torch.randn(D,p,generator=g)/math.sqrt(D))
        self.E=nn.Parameter(torch.stack(E).to(dev))
        self.U=nn.Parameter(torch.stack(U).to(dev))
    def forward(self,xy,E=None,fast=False):
        e=self.E if E is None else E
        r=torch.arange(len(e),device=e.device)[:,None]
        z=e[r,xy[:,:,0]]*e[r,xy[:,:,1]]
        if fast and e.is_cuda:
            return 2*torch.bmm(z.half(),self.U.half()).float()
        return 2*torch.bmm(z,self.U)

@torch.no_grad()
def evalmod(m,te,p,ablate=False):
    E=m.E
    if ablate:
        arr=torch.arange(p,device=E.device)*(2*math.pi/p)
        def removed(k):
            u=torch.stack([torch.cos(k*arr),torch.sin(k*arr)],-1)*math.sqrt(2./p)
            return E-u@(u.T@E)
        sub=[removed(1),removed(7)]
    sums=torch.zeros((len(E),5),device=E.device)
    for x in te.split(256,1):
        y=x.sum(-1)%p
        z=m(x)
        sums[:,0]+=(z.argmax(-1)==y).sum(-1)
        a=F.cross_entropy(z.transpose(1,2),y,reduction='none')
        sums[:,1]+=a.sum(-1)
        if ablate:
            def loss(e):return F.cross_entropy(m(x,E=e).transpose(1,2),y,reduction='none')
            sums[:,2]+=(loss(sub[0])-loss(sub[1])).sum(-1)
            yphi=(y[...,None]-torch.arange(p,device=y.device))*(2*math.pi/p)
            pr=(z/T).softmax(-1)
            sums[:,3]+=(pr*(yphi.cos()-(7*yphi).cos())).sum((-1,-2))
    return (sums/te.shape[1]).cpu().numpy()
