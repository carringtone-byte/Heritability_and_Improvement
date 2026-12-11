# Wrong-answer inheritance across the prime ladder

The original experiment included 61, 127, 251, 499, and 997. This report separates the original behavioral and G10 intervention results by prime and adds a larger precision stress sweep. The original trained parents and their packets remain archived.

## Original G10 causal interventions by prime

Each prime contributes six trained parents and six engineered certified mixtures. The three-bit method uses fixed binary comparisons and the public single-component receiver. The five-contrast receiver at 20 bits per contrast fits the raw gain mixture. These models use their raw learned weights at inference. The 3-bit and 100-bit arms are assessed with the same held-out phase probes.

| Prime | Optimized 3-bit certificates at G10 | 80-bit ratio certificates | 100-bit ratio certificates | 3-bit preferred-phase following | 3-bit accuracy after deletion |
|---:|---:|---:|---:|---:|---:|
| 61 | 12/12 | 12/12 | 12/12 | 100.0% | 9.68% |
| 127 | 12/12 | 12/12 | 12/12 | 100.0% | 4.77% |
| 251 | 12/12 | 12/12 | 12/12 | 100.0% | 2.52% |
| 499 | 12/12 | 12/12 | 12/12 | 100.0% | 2.00% |
| 997 | 12/12 | 11/12 | 12/12 | 100.0% | 1.09% |

Every optimized three-bit lineage also retained 100% clean arithmetic accuracy on equal-reliability inputs. Its strongest-alternative shift left the answer unchanged on every held-out example.

## New precision stress sweep

![Sensitivity to packet bits stratified by modulus](figures/12_FOURIER_WRONG_MODULUS_SCALING.png)

The new sweep uses 120 synthetic mixtures per prime, balanced across preferred frequencies and spanning 55%, 70%, 85%, and 95% of their exact leakage boundary. Each codec must keep a strictly positive worst-case margin at every handoff. The child creates a fresh softmax readout and sends its own next packet. These larger cohorts measure exact robustness and gain fidelity. The held-out intervention rates above come from the original trained-parent and certified-mixture cohorts.

The global codec uses five fixed-range log-ratio symbols. The residual codec sends three route bits and five narrower symbols relative to the decoded route's public response. An out-of-range residual counts as a failed handoff.

The threshold below is the lowest tested payload that passed every mixture and continued to do so at every higher **tested** payload. This definition handles quantization's non-monotonic boundary effects. It is a measured threshold for these codebooks, rather than an information-theoretic minimum.

| Prime | Global tested threshold | Residual tested threshold | At common 53-bit residual budget |
|---:|---:|---:|---:|
| 61 | 65 bits | 38 bits | 120/120 |
| 127 | 75 bits | 48 bits | 120/120 |
| 251 | 85 bits | 53 bits | 120/120 |
| 499 | 95 bits | 58 bits | 117/120 |
| 997 | 110 bits | 58 bits | 118/120 |

A descriptive fit over the five primes gives 11.0 extra global bits per modulus doubling and 5.0 extra residual bits. The global result is close to the 10 bits per doubling suggested by five real coordinates at O(p⁻²) precision. These fitted rates summarize the observed ladder. The route-local rate depends on the mixture distribution and shared coding ranges.

Three bits encode which discrete route was used. The payload needed to transmit a mixture to sufficient numerical accuracy is a separate quantity. A whole-simplex codec must resolve small score differences as p grows. The residual representation uses shared knowledge of the certified model class to spend its bits locally. The extra public range and the codebook are included in the protocol and excluded from each packet's payload.

[Main wrong-answer study](FOURIER_WRONG_GENOTYPE.md)
