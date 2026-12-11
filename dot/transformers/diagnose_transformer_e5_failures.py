"""Exploratory E5 failure analysis; no training or changes to locked scores."""
import csv
import json
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
from transformer_calibration import split, label
from transformer_e1 import P, MODES, basis
from transformer_e2_candidate import digest, model_from
from transformer_sixhour_e5_bank import ROOT, BLOCKS, CFG, GRID

D=ROOT.with_name("e5_failure_interp")
N=8

def accuracy(z,y):
    return float((z.argmax(-1)==y).double().mean())

def stages(m,x):
    e=m.E
    h,d=m.heads,m.d
    q=m.q(e[-1]).view(h,d//h)
    k,v=m.kv(e).reshape(P+1,2,h,d//h).unbind(1)
    t=((k*q).sum(-1)/(d//h)**.5).softmax(0)
    i,j=x.unbind(-1)
    a=t[torch.stack((i,j,torch.full_like(i,P)),1)]
    a=a/a.sum(1,keepdim=True)
    z=(a[...,None]*v[torch.stack((i,j,torch.full_like(i,P)),1)]).sum(1)
    uniform=(v[i]+v[j]+v[-1])/3
    pre=m.o(z.flatten(1))+e[-1]
    feed=m.b(F.relu(m.a(pre)))
    upre=m.o(uniform.flatten(1))+e[-1]
    return z,pre,feed,upre

def probes(m,tr,te,bt):
    # Linear phase decodability, fixed ridge estimated exclusively on training pairs.
    a=stages(m,tr); b=stages(m,te)
    st=[a[0].flatten(1),a[1],a[2],a[1]+a[2]]
    se=[b[0].flatten(1),b[1],b[2],b[1]+b[2]]
    vals={}
    for name,z,v in zip(("heads","pre","mlp","post"),st,se):
        z,v=z.double(),v.double()
        x=z-z.mean(0)
        g=x.T@x
        w=torch.linalg.solve(g+(.01*g.trace()/len(g)).clamp_min(1e-9)*torch.eye(len(g)),x.T@(bt[label(tr,P)]-bt[label(tr,P)].mean(0)))
        zz=(v-z.mean(0))@w+bt[label(tr,P)].mean(0)
        vals["phase_probe_"+name]=accuracy(zz@bt.T,label(te,P))
    return vals

def diagnostic(m,tr,va,te,k,ids):
    y=label(te,P)
    z=m(te).double()
    b=basis(k,z); alt=basis(7 if k==1 else 1,z)
    q=z@b
    A=q.norm(dim=1)
    ideal=b[y]/b[y].norm(dim=1,keepdim=True)
    theta=torch.atan2(q[:,1],q[:,0])-torch.atan2(ideal[:,1],ideal[:,0])
    signed=torch.atan2(theta.sin(),theta.cos())
    target=q@b.T
    other=z-z.mean(1,keepdim=True)-target
    oracle=(A[:,None]*ideal)@b.T
    # Competing causal explanations at the same Fourier magnitude.
    pred=z.argmax(-1)
    wrong=(pred!=y)
    offset=((pred-y)*k)%P
    geom={"acc":accuracy(z,y),"train_acc":accuracy(m(tr),label(tr,P)),
          "train_packet_acc":accuracy(m(tr[ids]),label(tr[ids],P)),
          "val_acc":accuracy(m(va),label(va,P)),"target_only":accuracy(target,y),
          "without_output_target":accuracy(other,y),
          "oracle_phase_same_amplitude":accuracy(oracle+other,y),
          "oracle_only_sanity":accuracy(oracle,y),
          "near_error_count":int(((offset==1)|(offset==P-1)).sum()),"num_errors":int(wrong.sum()),
          "phase_alignment":float(signed.cos().mean()),
          "phase_mae_bins":float(signed.abs().mean()*P/(2*np.pi)),
          "single_row_power_share":float(target.square().sum()/(target+other).square().sum()),
          "mean_pattern_power_share":float(((q*ideal).sum(-1).mean().square() + (q*torch.stack((-ideal[:,1],ideal[:,0]),dim=1)).sum(-1).mean().square()) / (target+other).square().sum(1).mean()),
          "amplitude":float(A.mean()),
          "target_correct_lost":int(((target.argmax(-1)==y)&wrong).sum()),
          "target_wrong_rescued_by_residual":int(((target.argmax(-1)!=y)&~wrong).sum())}
    r=torch.arange(len(y))
    competitor=(oracle+other).scatter(1,y[:,None],-float("inf")).argmax(1)
    geom["oracle_phase_margin_target"]=float((oracle[r,y]-oracle[r,competitor]).mean())
    geom["oracle_phase_margin_residual"]=float((other[r,y]-other[r,competitor]).mean())
    # Estimate one global residual weight on validation only, using a fixed grid.
    zv=m(va).double()
    tv=(zv@b)@b.T
    rv=zv-zv.mean(1,keepdim=True)-tv
    doses=(1.,.75,.5,.25,.125,0.)
    ss=[accuracy(tv+w*rv,label(va,P)) for w in doses]
    best=doses[int(np.argmax(ss))]
    ztr=m(tr).double()
    trim=(ztr@b)@b.T
    geom["train_target_only"]=accuracy(trim,label(tr,P))
    geom["train_validated_residual_shrink"]=accuracy(trim+best*(ztr-ztr.mean(1,keepdim=True)-trim),label(tr,P))
    geom["validation_residual_weight"]=float(best)
    geom["validated_residual_shrink"]=accuracy(target+best*other,y)
    for i,w in enumerate(doses):
        geom["residual_curve_"+str(i)]=accuracy(target+w*other,y)
        geom["oracle_residual_curve_"+str(i)]=accuracy(oracle+w*other,y)
    # Prediction of a constant angular correction using the validation circular mean (not test labels).
    vz=m(va).double()@b
    vy=b[label(va,P)]
    da=torch.atan2(vy[:,1],vy[:,0])-torch.atan2(vz[:,1],vz[:,0])
    c=torch.atan2(da.sin().mean(),da.cos().mean())
    rot=torch.stack((torch.stack((c.cos(),c.sin())),torch.stack((-c.sin(),c.cos()))))
    geom["validated_global_rotation"]=accuracy(q@rot@b.T+other,y)
    # Conditional CE effect: embedding-target deletion also hurts rows already answered incorrectly.
    be=b.float()
    E=torch.cat((m.E[:P]-be@(be.T@m.E[:P]),m.E[P:]))
    z_del=m(te,E=E)
    ae=alt.float()
    EE=torch.cat((m.E[:P]-ae@(ae.T@m.E[:P]),m.E[P:]))
    z_alt=m(te,E=EE)
    causal=F.cross_entropy(z_del,y,reduction="none").double()-F.cross_entropy(z_alt,y,reduction="none").double()
    geom.update(embed_delete_acc=accuracy(z_del,y),embed_signed_ce=float(causal.mean()),
                embed_signed_ce_wrong_sum=float(causal[wrong].sum()),
                embed_signed_ce_correct_sum=float(causal[~wrong].sum()))
    h,pre,feed,upre=stages(m,te)
    assert torch.allclose(m.u(pre+feed).double(),z,atol=2e-4,rtol=4e-5)
    geom["mlp_only_logits"]=accuracy(m.u(feed),y)
    geom["pre_mlp_logits"]=accuracy(m.u(pre),y)
    geom["uniform_attention"]=accuracy(m.u(upre+m.b(F.relu(m.a(upre)))),y)
    for i in range(m.heads):
        keep=(torch.arange(m.heads)!=i).float()
        geom["head_drop_"+str(i)]=accuracy(m(te,mask_heads=keep),y)
    geom.update(probes(m,tr,te,b))
    return geom

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    D.mkdir(exist_ok=True)
    result=json.loads((ROOT/"heldout.json").read_bytes())
    bank=json.loads((ROOT/"bank_dev.json").read_bytes())
    frozen=json.loads((ROOT/"locked_policy.json").read_bytes())
    assert result["locked_policy_sha256"]==digest(ROOT/"locked_policy.json")
    assert frozen["bank_sha256"]==digest(ROOT/"bank_dev.json")
    rows=[]
    for (_, (root,sd)) in BLOCKS:
        tr,va,te=split(P,sd,CFG["fraction"])
        for k in MODES:
            for i in [-1,*range(N)]:
                name=f"k{k}_founder.pt" if i==-1 else f"k{k}_r1_a{i}.pt"
                f=ROOT/str(root)/name
                h=digest(f)
                assert h==bank["hashes"][str(f.relative_to(ROOT))]
                c=torch.load(f,map_location="cpu",weights_only=True)
                m=model_from(c,CFG["d"],"cpu")
                ids=c["spec"]["ids"] if i!=-1 else torch.load(ROOT/str(root)/f"k{k}_r1_a0.pt",map_location="cpu",weights_only=True)["spec"]["ids"]
                vals=diagnostic(m,tr,va,te,k,ids)
                if i!=-1:
                    ref=next(r for r in result["scores"] if (r["root"],r["mode"],r["recipe"])==(root,k,i))
                    assert ref["sha256"]==h and abs(vals["acc"]-ref["test"]["accuracy"])<1e-7
                    assert abs(vals["embed_signed_ce"]-(ref["test"]["causal"]*(1 if k==1 else -1)))<1e-4
                lr,wd,pk=GRID[i] if i!=-1 else (.003,1.,-1)
                rows.append(dict(root=root,mode=k,recipe=i,lr=lr,wd=wd,packet=pk,sha256=h,**vals))
    keys=list(rows[0])
    with (D/"checkpoint_diagnostics.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    cols=keys[7:]
    means=lambda r: {k:float(np.mean([s[k] for s in r])) for k in cols}
    sol={(r["root"],r["mode"],r["recipe"]):r for r in rows if r["recipe"]>=0}
    expected={}
    for j,name in enumerate(frozen["arms"]):
        eps=[]
        for ep in frozen["episodes"]:
            x=np.asarray([[sol[ep["root"],ep["mode"],i][k] for k in cols] for i in range(N)])
            eps.append(np.array(ep["weights"][j])@x)
        expected[name]=dict(zip(cols,np.mean(eps,0).tolist()))
    children=list(sol.values())
    tab={name:means([r for r in children if np.isclose(r[axis],value)]) for axis,opts in
         (("lr",(.0021,.0043)),("wd",(.5,2.)),("packet",(0,1))) for name,value in [(f"{axis}_{v}",v) for v in opts]}
    for root,_ in [b for _,b in BLOCKS]:
        tab[f"root_{root}"]=means([r for r in children if r["root"]==root])
    out=dict(n_children=len(children),n_founders=len(rows)-len(children),n_assessment_roots=len(BLOCKS),
             founders=means([r for r in rows if r["recipe"]==-1]),children=means(children),
             expected=expected,factor_means=tab)
    (D/"analysis.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps({k:out[k] for k in ("n_children","founders","children","expected")},indent=2))

if __name__=="__main__":
    main()
