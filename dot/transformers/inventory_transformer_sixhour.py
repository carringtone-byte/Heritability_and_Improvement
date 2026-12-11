"""Inventory only. Include incomplete fits as saved, never as scored."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

D=Path(__file__).resolve().parent
R=D/"transformer_runs"
E2=R/"e2_sixhour_pilot"
E3=R/"e3_sixhour"
E5=R/"e5_sixhour_bank"


def read(p):
    return json.loads(p.read_bytes())


def inventory(complete):
    checks={}
    for q in read(E2/"search.json")["roots"]:
        d=E2/str(q["root"])
        checks[d/q["founder_path"]]=q["founder_sha256"]
        for rr in q["rounds"]:
            checks.update((d/f,h) for f,h in zip(rr["candidate_paths"],rr["candidate_sha256"],strict=True))
        checks.update((d/k["path"],k["sha256"]) for k in q["factorial"])
    assert len(checks)==1000
    for row in read(E3/"heldout.json")["scored"]:
        checks[E3/row["path"]]=row["sha256"]
    assert len(checks)==1048
    if complete:
        checks.update((E5/p,h) for p,h in read(E5/"bank_dev.json")["hashes"].items())
        checks.update((E5/p,h) for p,h in read(E5/"locked_policy.json")["updaters"].items())
    rows=[]
    for folder in (E2,E3,E5,R/"e2_search_locked"):
        if not complete and folder==E5:
            continue
        for f in sorted(folder.rglob("*.pt")):
            out=f.relative_to(R)
            h=hashlib.sha256(f.read_bytes()).hexdigest()
            previous=checks.pop(f,None)
            if previous is not None and previous!=h:
                raise ValueError(f"mismatched retained checkpoint: {out}")
            if folder==E2:
                orig=R/"e2_search_locked"/f.relative_to(E2)
                provenance=("linked archive" if orig.exists() and os.path.samefile(orig,f) else
                            "copied archive" if orig.exists() else "new pilot fit")
            elif folder==R/"e2_search_locked":
                provenance="superseded run; kept separate"
            else:
                provenance="pilot artifact"
            rows.append((str(out).replace(chr(92),"/"),f.stat().st_size,h,
                         "matched audit" if previous else "inventory hash",provenance))
    if checks:
        raise ValueError(f"{len(checks)} required weight files are missing")
    out=R/"sixhour_final_report"
    out.mkdir(exist_ok=True)
    dest=out/("checkpoint_inventory.csv" if complete else "checkpoint_inventory_pre_e5.csv")
    with dest.open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(("path_relative_to_transformer_runs","bytes","sha256","verification","provenance"))
        w.writerows(rows)
    print(f"{len(rows)} files recorded in {dest.name}; weight files remain in original directories")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--final",action="store_true")
    inventory(p.parse_args().final)
