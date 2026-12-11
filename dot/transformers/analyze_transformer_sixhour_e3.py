"""Summarize closed E3 endpoints, root-matched contrasts and causal probes."""
import csv
import json

import numpy as np

from transformer_e1 import savejson
from transformer_e2_candidate import digest
from transformer_sixhour_e3 import ARMS, DEST

KEYS=("acc", "signed_power", "signed_deletion", "target_shift", "alternative_shift",
      "shift_discrimination", "mlp_drop_nats", "mlp_ablation_acc", "joint_pass")


def measure(row):
    q=row["outcome"]
    k=row["mode"]
    s=1 if k==1 else -1
    hit=q["phase_target"]["target_plus_two"]
    alt=q["phase_alternative"]["target_plus_two"]
    power=s*q["spectral"]
    dependence=s*q["causal"]
    return np.array([q["accuracy"],power,dependence,hit,alt,hit-alt,
                     q["mlp_ablation_ce_delta"],q["mlp_ablation_accuracy"],
                     float(q["accuracy"]>=.90 and min(power,dependence)>=.02)])


def analyze(path=DEST):
    src=path/"heldout.json"
    payload=json.loads(src.read_bytes())
    rows=payload["scored"]
    checkpoints={(r["root"],r["mode"],r["arm"]):r for r in rows}
    roots=sorted({r["root"] for r in rows})
    assert len(checkpoints)==len(rows)==len(ARMS)*len(roots)*2
    for r in rows:
        assert digest(path/r["path"])==r["sha256"]
    if not roots:
        savejson(path/"analysis.json",dict(count=0,censored=payload["censored"]))
        return
    val={a:np.array([np.mean([measure(checkpoints[w,k,a]) for k in (1,7)],axis=0)
                     for w in roots]) for a in ARMS}
    inds=np.random.default_rng(213551).integers(len(roots),size=(8000,len(roots)))
    def report(xx):
        return {k:dict(mean=float(xx[:,j].mean()),root_values=xx[:,j].tolist(),
                       bootstrap=np.quantile(xx[inds,j].mean(1),[.025,.975]).tolist())
                for j,k in enumerate(KEYS)}
    pairs=[(f"live_{t:02d}","live_00") for t in (10,30,50,70,100)]
    pairs += [("live_100","shuffled_live"),("live_00","opposite_founder"),
              ("live_100","withdrawal"),("withdrawal_then_repair","withdrawal_then_live"),
              ("withdrawal_then_repair","withdrawal_then_shuffle")]
    # Both orientations of the matched replacement pair are tracked; no
    # duplicate repetitions of its same raw model are treated as new seeds.
    score=dict(roots=roots,censored=payload["censored"],count=len(rows),
               heldout_sha256=digest(src),
               top1_reversal_changes=sum(r["outcome"]["operand_reversal_top1_changes"] for r in rows),
               absolute_reversal_max=max(r["outcome"]["operand_reversal_max_logit_delta"] for r in rows),
               per_arm={a:report(x) for a,x in val.items()},
               contrasts={a+" - "+b:report(val[a]-val[b]) for a,b in pairs})
    savejson(path/"analysis.json",score)
    with (path/"endpoints.csv").open("w",newline="",encoding="utf8") as f:
        t=csv.writer(f)
        t.writerow(("root","mode","arm",*KEYS,"head0","head1","head2","head3","sha256"))
        for r in rows:
            t.writerow((r["root"],r["mode"],r["arm"],*measure(r),*r["outcome"]["head_ce_delta"],r["sha256"]))
    print(f"E3: {len(rows)} fresh endpoint hashes; {len(roots)} paired roots; censored {payload['censored']}")


if __name__=="__main__":
    analyze()
