"""Cross-check the scalable confirmatory analyzer against frozen mod-31 data."""
import json
from pathlib import Path
from analyze_transformer_e1_scale import analyze

d=Path(__file__).resolve().parent/"transformer_runs/e1_locked"
data=json.loads((d/"result.json").read_bytes())
expected=json.loads((d/"analysis.json").read_bytes())
args=dict(modulus=31,test_scored=True,roots=[
    dict(root=r["root"],split=r["split"],founders={k:v["score"] for k,v in r["founders"].items()},
         generations=[{arm:z["score"] for arm,z in g.items()} for g in r["generations"]])
    for r in data["roots"] ])
computed=analyze(args)
assert computed["sustained_gate"]==expected["sustained_gate"]
assert computed["gates"]==dict(founders=True,arithmetic=False,spectral=True,causal=True)
for g, ref in zip(computed["generations"],data["endpoints"]):
    assert g["generation"]==ref["g"]
    assert abs(g["live_accuracy_min"]-ref["soft_min_accuracy"])<1e-7
    for m in ("spectral","causal"):
        assert all(abs(r["live_minus_shuffle"][m]-x)<1e-7
                   for r,x in zip(g["roots"],ref[m+"_paired"]))
print("All 100 generation-by-root paired effects and primary gates reproduce mod 31.")

