"""Inventory retained student and updater weights, including completed in-flight shards."""
from pathlib import Path
import hashlib,json
from collections import Counter
from datetime import datetime,timezone
D=Path(__file__).resolve().parent
def main():
    out=[]; counts=Counter()
    for f in sorted((D/'bank'/'competence').glob('*.pt')):
        j=f.with_suffix('.json')
        # The atomic shard pair becomes visible only when both pieces are committed.
        if not j.is_file():continue
        part,modulus,_=f.stem.split('_')
        rows=json.loads(j.read_bytes())
        n=sum(sum(len(v['score']) for v in r['history']) for r in rows)
        counts['student_checkpoints']+=n
        out.append(dict(path=f.relative_to(D).as_posix(),part=part,p=int(modulus),states=n,role='student'))
    for f in sorted((D/'results').glob('competence_*_state.json')):
        x=json.loads(f.read_bytes());n=sum(len(h) for root in x['roots'] for h in root['h'].values())
        counts['updater_snapshots']+=n
        out.append(dict(path=f.relative_to(D).as_posix(),p=x['p'],states=n,role='updater'))
    for r in out:
        f=D/r['path']; h=hashlib.sha256()
        with f.open('rb') as s:
            for chunk in iter(lambda:s.read(2**20),b''):h.update(chunk)
        r.update(bytes=f.stat().st_size,sha256=h.hexdigest())
    prev=[]
    for p in sorted((D/'results').glob('competence_verified_*.json')):
        j=json.loads(p.read_bytes())
        prev.append(dict(p=j['p'],checkpoints=j['readout_weight_states'],max_delta=j['max_delta']))
    data=dict(created_utc=datetime.now(timezone.utc).isoformat(),coverage=dict(counts),verified=prev,
        description='Includes every complete shard containing saved model weights at measured training steps, and all emitted teaching-policy and updater weight snapshots. Does not include student optimizer state or every minibatch step.',files=out)
    f=D/'results'/'RSI3_Weight_Checkpoint_Index.json'
    temp=f.with_suffix('.json.tmp');temp.write_text(json.dumps(data,indent=2),encoding='utf-8');temp.replace(f)
    print(json.dumps(dict(coverage=dict(counts),files=len(out),verified=prev),indent=2))
if __name__=='__main__':main()

