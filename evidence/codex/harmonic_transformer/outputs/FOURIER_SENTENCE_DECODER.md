# Causal sentence decoders and Fourier inheritance

The structured decoder was run across 6 primes, three example budgets, two controller widths, and six seed blocks through G10. A separate plain decoder-only language model was trained from sentence pairs at every prime. The measured results distinguish a learned lexical interface, learned phase composition, and inherited routing.

At the largest modulus the packet lineage gained 53.6% in arithmetic accuracy from G0 to G10. Across the six moduli its minimum G10 exact certificate rate was 100.0%. The frozen updater reached 100.0% on the same metric. G10 updaters had lower mean gains than G0 updaters on the matched fresh recipients at all six primes. These results establish bounded route inheritance in this setup. The fresh-recipient comparison provides no evidence that the ability to improve a fresh policy increased.

![Sentence decoding and mechanistic tests](figures/14_FOURIER_SENTENCE_DECODER.png)

Stored and hash-verified 534 checkpoint files (307.4 MiB), including all stored teacher, updater and student states. The audit includes 42,768 phase-intervention rows, 4,752 actual sentence forwards, 30 lexical checkpoints and 288 raw language-model checkpoints.

Structured training took 12.7 minutes and the initial phase audit took 3.6 minutes on this workstation. Plain language-model training took 9.1 minutes on CUDA. The workloads overlapped.

## Literal sentence tests

The modulus is given as runtime context. Both operands are read from the number words. The wraparound prompt adds p−1 to p−2 and expects p−3. Sequence MAP uses the exact probability of each English answer. Greedy inference chooses one next token at a time from the trie marginals; an early common prefix can have more mass than the prefix of the best individual answer.

| Modulus | G10 instances | One plus one MAP | One plus one greedy | Wraparound MAP | Wraparound greedy |
|---:|---:|---:|---:|---:|---:|
| 31 | 36 | 100.0% | 100.0% | 100.0% | 100.0% |
| 61 | 36 | 100.0% | 33.3% | 100.0% | 66.7% |
| 127 | 36 | 100.0% | 0.0% | 100.0% | 83.3% |
| 251 | 36 | 100.0% | 0.0% | 100.0% | 16.7% |
| 499 | 36 | 100.0% | 0.0% | 100.0% | 33.3% |
| 997 | 36 | 100.0% | 0.0% | 100.0% | 0.0% |

## Lexical decoder measurements

The final models decoded 100.00% of their registered lexical forms and 100.00% of sampled uncached sentence pairs. There were 0 disagreements between the fast operand cache and full sentence parsing. The first operand stayed isolated in 100.0% of matched tests when the second operand text changed.

The parser was trained to read the registered number vocabulary. Pair holdouts test arithmetic and composition of known number words. General lexical extrapolation is outside that design. Residual probes use a digit classifier fit on one subset of number identities and evaluated on another.

| Lexical update step | Exact parsing | Embedding probe | First-layer probe | Final-layer probe |
|---:|---:|---:|---:|---:|
| 0 | 0.10% | 0.32% | 85.70% | 95.16% |
| 128 | 100.00% | 0.32% | 90.38% | 100.00% |
| 512 | 100.00% | 0.32% | 89.55% | 100.00% |
| 1024 | 100.00% | 0.32% | 89.39% | 100.00% |
| 2048 | 100.00% | 0.32% | 89.88% | 100.00% |

| Final lexical intervention | Exact parsing |
|---|---:|
| position 2 | 5.28% |
| position 0 | 9.99% |
| position 3 | 24.99% |
| attention 0 | 37.18% |
| attention 1 | 42.45% |

Replacement of the delimiter residual before the second layer moved the decoded number to the donor in 9.38% of matched cases. The raw audit retains individual head and residual transplants, token-position lesions, attention mass by lexical word and head weight norms. Head indices are descriptive across independently initialized models.

## Recursive arithmetic and causal specificity

These are partially redundant held-out operand conditions. At each stored generation the audit evaluates removal of every mode, a matched phase shift at every mode, log-loss changes, spectral energy, and both conditional and measured-phase margins.

| Modulus | G0 → G10 arithmetic | G10 founder route | Preferred phase follow | After preferred deletion | All alternatives, worst invariance | Learned-phase certificate |
|---:|---:|---:|---:|---:|---:|---:|
| 31 | 100.00% → 100.00% | 100.00% | 100.00% | 17.77% | 100.00% | 100.00% |
| 61 | 93.46% → 100.00% | 100.00% | 100.00% | 8.97% | 100.00% | 100.00% |
| 127 | 76.50% → 100.00% | 100.00% | 100.00% | 5.50% | 100.00% | 100.00% |
| 251 | 58.85% → 100.00% | 100.00% | 100.00% | 2.66% | 100.00% | 100.00% |
| 499 | 50.69% → 100.00% | 100.00% | 100.00% | 1.62% | 100.00% | 100.00% |
| 997 | 46.41% → 100.00% | 100.00% | 100.00% | 0.69% | 100.00% | 100.00% |

The exact certificate below uses the learned preferred phase and minimizes its score margin over every wrong residue and all possible phases of its competitors. For each rival frequency k and output offset d, its worst-case contribution is 2 w[k] |sin(π k d / p)|. Rivals can attain their separate worst cases simultaneously at a fixed offset. The tight test subtracts their sum from the preferred margin at each d and then takes the minimum. An isolated, correctly phased channel has nearest-rival margin w[k] (1 − cos(2π/p)), which shrinks as p⁻² because each tested frequency is invertible modulo p. The preceding table uses the conservative uniform rival bound and can undercount certified examples.

| Modulus | G10 exact certificate: packet | Frozen updater | Arithmetic only |
|---:|---:|---:|---:|
| 31 | 100.00% | 100.00% | 0.00% |
| 61 | 100.00% | 100.00% | 0.00% |
| 127 | 100.00% | 100.00% | 0.00% |
| 251 | 100.00% | 100.00% | 0.00% |
| 499 | 100.00% | 100.00% | 0.00% |
| 997 | 100.00% | 100.00% | 0.00% |

Spectral drift is total variation between the six fractional logit-energy components of a founder and its descendant, on the same held-out cases. Low drift can coexist with changing decisiveness when competing modes carry little energy.

| Modulus | Packet G10 drift | Frozen updater G10 drift | Arithmetic-only G10 drift |
|---:|---:|---:|---:|
| 31 | 0.0000 | 0.0000 | 0.8332 |
| 61 | 0.0000 | 0.0000 | 0.8331 |
| 127 | 0.0000 | 0.0000 | 0.8332 |
| 251 | 0.0000 | 0.0000 | 0.8332 |
| 499 | 0.0000 | 0.0000 | 0.8332 |
| 997 | 0.0000 | 0.0000 | 0.8332 |

## Seed uncertainty and scaling

![Modulus scaling and fresh recipients](figures/15_FOURIER_SENTENCE_SCALING.png)

Intervals are percentile bootstraps over six matched seed blocks. The arithmetic gain is the paired G10 minus G0 difference, and the certificate contrast compares packet and arithmetic-only G10 using the conservative certificate. A zero-width interval here means that all six observed seed summaries agreed.

| Modulus | Arithmetic change | G10 founder route | Certificate contrast |
|---:|---:|---:|---:|
| 31 | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| 61 | 6.5% [3.4%, 9.4%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| 127 | 23.5% [13.0%, 32.4%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| 251 | 41.1% [30.6%, 51.7%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| 499 | 49.3% [42.8%, 55.1%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| 997 | 53.6% [44.4%, 63.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |

The exponents are joint log-log fits over the measured grid. Effective pair count reflects the available training pairs at each prime. Plain-model token NLL is normalized by log modulus. Phase fits use checkpoints at steps 16 and 32 because later checkpoints approach the arithmetic precision floor. Those two points identify a local slope over the observed interval. One controller width enters the phase fit because the weights are shared across widths. Leave-one-prime ranges and residual errors are retained in the analysis JSON. These empirical exponents describe this finite grid.

| Outcome | Predictor | Exponent | 95% seed interval | Leave-one-prime range |
|---|---|---:|---:|---:|
| Phase angular RMSE | p | -0.380 | [-0.501, -0.258] | [-0.492, -0.230] |
| Phase angular RMSE | n_actual | -2.116 | [-2.198, -2.039] | [-2.150, -2.039] |
| Phase angular RMSE | step | -20.856 | [-20.989, -20.714] | [-20.966, -20.799] |
| Structured training arithmetic operations | p | 0.439 | [0.439, 0.439] | [0.374, 0.501] |
| Structured training arithmetic operations | n_actual | -0.009 | [-0.009, -0.009] | [-0.011, -0.000] |
| Structured training arithmetic operations | width | 1.573 | [1.573, 1.573] | [1.395, 1.768] |
| Plain decoder normalized token NLL | p | -0.136 | [-0.152, -0.124] | [-0.155, -0.125] |
| Plain decoder normalized token NLL | n_actual | -0.294 | [-0.305, -0.285] | [-0.305, -0.289] |
| Plain decoder normalized token NLL | step | 0.138 | [0.132, 0.146] | [0.129, 0.154] |
| Plain decoder token NLL | p | 0.062 | [0.047, 0.075] | [0.030, 0.073] |
| Plain decoder token NLL | n_actual | -0.285 | [-0.297, -0.276] | [-0.305, -0.281] |
| Plain decoder token NLL | step | 0.138 | [0.132, 0.146] | [0.129, 0.154] |

Fits through phase updates 16 and 32 predicted the separately scored step 64 with mean absolute log errors of 11.788 (power law) and 26.182 (exponential). Step 64 is close to the arithmetic precision floor, which limits what the forecast comparison can establish about late-time convergence.

The compute fit uses 358,986,727,872 estimated structured-stage operations across the training ledgers. It excludes the shared lexical training, the plain decoder, checkpoint audits and unmetered runtime overhead.

The phase audit covers 9,504 saved optimizer snapshots. It erases each cross-product term independently and measures angular RMSE over held-out cases. Angles are in radians.

| Phase update step | Intact | cos × cos removed | cos × sin removed | sin × cos removed | sin × sin removed |
|---:|---:|---:|---:|---:|---:|
| 16 | 3.87e-07 | 0.53 | 0.525 | 0.527 | 0.519 |
| 32 | 7.78e-12 | 0.53 | 0.525 | 0.527 | 0.519 |
| 64 | 1.43e-15 | 0.53 | 0.525 | 0.527 | 0.519 |
| 128 | 1.43e-15 | 0.53 | 0.525 | 0.527 | 0.519 |

## Matched fresh-recipient comparison

In this supplemental audit, the untrained, G0 and G10 updaters receive identical fresh policies, solver starts and feedback within each seed and modulus. The audit uses the 512-example, width-16 checkpoints and shares a frozen arithmetic phase fit for all three transplanted updaters. Each receives two policy update steps and identical candidate evaluation. Gain measures the increase in preferred-route log odds after a freshly trained student is taught by the updated policy.

| Modulus | Untrained updater gain | G0 gain | G10 gain | G10 minus G0, 95% seed interval | G10 minus G0 arithmetic |
|---:|---:|---:|---:|---:|---:|
| 31 | 0.246 | 3.819 | 3.276 | -0.543 [-1.579, 0.000] | +0.00% |
| 61 | 0.129 | 3.945 | 3.363 | -0.582 [-1.697, 0.000] | -1.39% |
| 127 | 0.234 | 3.944 | 3.904 | -0.040 [-0.122, 0.001] | +0.00% |
| 251 | 0.234 | 3.944 | 3.907 | -0.037 [-0.121, 0.012] | +0.35% |
| 499 | 0.234 | 3.944 | 3.905 | -0.039 [-0.122, 0.005] | -0.58% |
| 997 | 0.234 | 3.944 | 3.905 | -0.039 [-0.121, 0.005] | -0.93% |

## Plain sentence language model

This control predicts natural answer tokens from a causal text prefix and receives no lexical readout, separate arithmetic phase factors, or constrained answer trie. The baseline table uses unseen arithmetic pairs and free greedy token generation. The per-checkpoint circuit audit includes all head ablations, both attention and MLP removals, donor activation patches, a residual-to-token lens, and spectra of legal number-word answer likelihoods. Those spectra are correlational since this model has no native Fourier route for exact interventions.

| Modulus | Final greedy exact | Final token NLL | Literal one plus one exact |
|---:|---:|---:|---:|
| 31 | 12.11% | 2.1547 | 91.67% |
| 61 | 11.33% | 2.0921 | 8.33% |
| 127 | 3.65% | 2.3978 | 0.00% |
| 251 | 1.82% | 2.3708 | 0.00% |
| 499 | 1.04% | 2.3124 | 0.00% |
| 997 | 0.65% | 2.6731 | 0.00% |

The structured model shares a learned lexical front end within each seed and uses a supplied Fourier basis and public answer spellings. Its recursive adaptive roles train routing and preserve a computation across fresh students. They do not re-learn the English front end at every generation.

[Protocol](../studies/FOURIER_SENTENCE_DECODER.md) · [Machine-readable analysis](../output/weights/FOURIER_SENTENCE_DECODER/analysis/sentence-analysis.json) · [Weight inventory](../output/weights/FOURIER_SENTENCE_DECODER/inventory.json)
