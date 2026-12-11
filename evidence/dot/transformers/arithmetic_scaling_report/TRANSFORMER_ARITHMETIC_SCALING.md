# Transformer modular addition at a fixed training budget

Three development seeds at each of six moduli. One-block Transformer, width 96,
learned embeddings, AdamW with a cosine tail, 6,000 updates and 512 draws with
replacement per update (3,072,000 draws), using grouped 80% training splits.
No founder signal, five-example packets, or held-out test scoring. The gate
requires mean validation accuracy of at least 95% and every seed at least 90%.
SD is sample standard deviation across three seeds, not an interval estimate.

| Modulus | Seed 1 | Seed 2 | Seed 3 | Mean | Seed SD (pp) | Gate |
|---:|---:|---:|---:|---:|---:|:---|
| 31 | 100.000% | 98.000% | 90.000% | 96.000% | 5.292 | Pass |
| 61 | 100.000% | 100.000% | 100.000% | 100.000% | 0.000 | Pass |
| 127 | 100.000% | 96.925% | 97.294% | 98.073% | 1.679 | Pass |
| 251 | 57.572% | 100.000% | 52.387% | 69.986% | 26.122 | Fail |
| 499 | 1.747% | 2.333% | 3.359% | 2.480% | 0.816 | Fail |
| 997 | 0.072% | 0.072% | 0.058% | 0.068% | 0.008 | Fail |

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
