"""Audit and summarize the fixed-budget arithmetic curve; no model scoring."""
import csv
from hashlib import sha256
import json
from math import log
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("transformer_runs")
OUT = ROOT / "arithmetic_scaling_report"
OUT.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_bytes())

rows, hashes, stats = [], [], []
for p in (31, 61, 127, 251, 499, 997):
    suffix = "matched_6k" if p <= 61 else "dev_6k"
    run = ROOT / f"scaling_p{p}_{suffix}"
    summary = read(run / "summary.json")
    assert len(summary["roots"]) == 3
    for row in summary["roots"]:
        cfg = row["config"].copy()
        seed, split_seed = cfg.pop("seed"), cfg.pop("split_seed")
        assert cfg.pop("force_replacement", False) == (p <= 61)
        assert cfg == dict(p=p, width=96, steps=6000, device="cuda", fraction=.8,
                           lr=.003, wd=1., batch=512, schedule="cosine_tail",
                           purpose="mode_blind_development")
        assert row["examples_seen"] == 3072000
        key = run / str(seed)
        assert read(key / "result.json") == row
        assert set(f.name for f in key.glob("*.pt")) == {
            "step_001500.pt", "step_003000.pt", "step_006000.pt"}
        for item in row["history"]:
            step, m = item["step"], item["validation"]
            assert m["count"] == row["splits"][1] and m["accuracy"] == m["correct"]/m["count"]
            filename = key / f"step_{step:06d}.pt"
            digest = sha256(filename.read_bytes()).hexdigest()
            if step == 6000:
                assert digest == row["checkpoint_sha256"]
            hashes.append({"file": filename.as_posix(), "sha256": digest})
            rows.append(dict(modulus=p, seed=seed, split_seed=split_seed, step=step,
                             train_pairs=row["splits"][0], correct=m["correct"], count=m["count"],
                             accuracy=m["accuracy"], loss_nats=m["ce"], parameters=row["parameters"],
                             uniform_loss_gap=log(p)-m["ce"]))
    a = [r["accuracy"] for r in rows if r["modulus"] == p and r["step"] == 6000]
    assert a == summary["endpoint_accuracy"]
    assert (min(a) >= .9 and mean(a) >= .95) == summary["gate_pass"]
    stats.append((p, a, mean(a), stdev(a), summary["gate_pass"]))
assert len(hashes) == 54 and len({x["file"] for x in hashes}) == 54
with (OUT / "arithmetic_scaling.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(OUT / "checkpoint_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
fmt = lambda v: f"{100*v:.3f}%"
tbl = ["| Modulus | Seed 1 | Seed 2 | Seed 3 | Mean | Seed SD (pp) | Gate |",
       "|---:|---:|---:|---:|---:|---:|:---|"]
for p,a,mu,sd,gate in stats:
    tbl.append(f"| {p} | {' | '.join(map(fmt,a))} | {fmt(mu)} | {100*sd:.3f} | {'Pass' if gate else 'Fail'} |")
opening = """# Transformer modular addition at a fixed training budget

Three development seeds at each of six moduli. One-block Transformer, width 96,
learned embeddings, AdamW with a cosine tail, 6,000 updates and 512 draws with
replacement per update (3,072,000 draws), using grouped 80% training splits.
No founder signal, five-example packets, or held-out test scoring. The gate
requires mean validation accuracy of at least 95% and every seed at least 90%.
SD is sample standard deviation across three seeds, not an interval estimate.

"""
ending = """

At mod 251 the supplemental matched 12k recipe reached 60.58%, 99.97%, and
60.70%, still below gate. Lower accuracy at large moduli does not measure loss
of Fourier inheritance: those models did not qualify for lineage testing.
Actual p499 weight/split seeds are those in the executable configuration and
CSV, not the earlier prose; its split seed numbers repeat p251 on a different
pair universe. The matched p31/p61 bridge is not the earlier lineage run.

This is a fixed-budget performance curve, not a compute scaling law: larger
moduli have different output dimensions and larger pair universes, so the same
updates do not imply equal effective passes or equal FLOPs. The recorded points
do not determine time to the accuracy threshold at moduli that failed.
All 54 designated snapshots are present and hashed; all 18 endpoint digests
were checked against training results.
"""
(OUT / "TRANSFORMER_ARITHMETIC_SCALING.md").write_text(opening + "\n".join(tbl) + ending,
                                                         encoding="utf-8")
print("\n".join(tbl))
