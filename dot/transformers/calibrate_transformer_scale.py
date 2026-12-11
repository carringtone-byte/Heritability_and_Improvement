"""Mode-blind mod-61 readiness pilot; no test scores or lineage selection."""
import argparse
from pathlib import Path

from transformer_calibration import fit

ROOT = Path(__file__).resolve().parent / "transformer_runs"
DEV_ROOTS = ((621107, 671119), (621137, 671141), (621151, 671161))
HORIZONS = (3000, 6000, 9000, 12000, 15000, 18000)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    p = 13 if a.smoke else 61
    base = ROOT / ("scaling_smoke" if a.smoke else "scaling_p61_dev")
    rows = []
    for seed, split in DEV_ROOTS[:1] if a.smoke else DEV_ROOTS:
        out = base / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        cfg = dict(p=p, d=24 if a.smoke else 96, activation="relu",
                   device="cpu" if a.smoke else "cuda", seed=seed, split=split,
                   fraction=.8, lr=.003, wd=1., batch=512,
                   steps=4 if a.smoke else HORIZONS[-1],
                   every=2 if a.smoke else HORIZONS[0])
        rows.append(fit(cfg, out, read_test=False))
    print("dev only", [(r["config"]["seed"], [(v["step"],v["validation"]["accuracy"])
                                              for v in r["history"]]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
