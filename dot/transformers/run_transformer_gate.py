"""Run only the frozen five-root validation on the branch; resume safely."""
import argparse, json, hashlib
from pathlib import Path
from transformer_calibration import fit
D=Path(__file__).resolve().parent
a=argparse.ArgumentParser(); a.add_argument('--version',choices=('v1','v2'),default='v1'); args=a.parse_args()
protocol=D/('transformer_calibration_lock.json' if args.version=='v1' else 'transformer_calibration_lock_v2.json')
j=json.loads(protocol.read_bytes())
roots=j.pop('roots'); fd=j.pop('mean_accuracy_floor'); fe=j.pop('each_accuracy_floor')
assert j.pop('heads')==4 and j.pop('schema')==1
out=D/'transformer_runs'/('locked_calibration' if args.version=='v1' else 'locked_calibration_v2');out.mkdir(parents=True,exist_ok=True)
rows=[]
for seed,split in roots:
    dst=out/str(seed);dst.mkdir(exist_ok=True)
    rows.append(fit(dict(j,seed=seed,split=split),dst,read_test=True))
a=[x['test']['accuracy'] for x in rows]; m=sum(a)/len(a)
r=dict(config_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),arithmetic_pass=min(a)>=fe and m>=fd,accuracy=a,mean=m,rows=rows)
f=out/'gate.json';t=f.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2),encoding='utf8');t.replace(f)
print({k:v for k,v in r.items() if k!='rows'},flush=True)
