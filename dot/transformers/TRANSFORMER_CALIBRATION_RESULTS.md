# Stage 0: learned-embedding Transformer clears mod-31 competence

The Transformer is a one-block, four-head, no-positional-code model with learned embeddings, d=96, a 384-wide ReLU MLP, and 116,640 trainable parameters. Standard scaled-dot-product attention at the readout is evaluated without forming unused operand queries. Unit tests match an explicit reference. The train/dev/test split contains 396/50/50 unordered pairs per root. Static recipe: full-batch AdamW, learning rate 0.003, decoupled decay 1.0. No packets, analytical Fourier input features, or engineered arithmetic operations in the model. The target is (a+b) mod 31.

The original 4,200-step lock failed: mean 94.4%; worst root 80%. After three development validation scores of 100/98/100% at 9,000 steps, the longer budget was applied to five new seed/split pairs. No V1 roots were reused.

| Weight seed | Split seed | Test correct | Test CE (nats) |
|---:|---:|---:|---:|
|221021|645313|50/50|0.003862|
|252269|645329|46/50|0.652029|
|282411|645353|50/50|0.000908|
|315223|645361|50/50|0.000677|
|341117|645367|48/50|0.108732|
|Total|5 split blocks|244/250|0.153241 mean|

The 97.6% average and 92% minimum pass the locked 95%/90% gate. Individual evaluation blocks are different draws from the same 496-pair universe and may overlap across roots; 250 is the total number of decisions, not 250 independent samples of new modular tasks. Validation and test are disjoint within each run. The 0.652-nat value on the weakest root means that accuracy alone hides residual high-confidence mistakes. The gate is mod-31 arithmetic competence, not evidence of a Fourier circuit, inheritance, or any scaling law.

Verification: all 70 retained V1 and 45 retained V2 checkpoints replayed with max metric discrepancy 0.0. Hashes are in transformer_runs/locked_calibration*/verification.json. The next stage uses deliberately steered founders and fresh, unprojected descendants. It includes an additional founder/child competence check before the ten-generation confirmatory run.
