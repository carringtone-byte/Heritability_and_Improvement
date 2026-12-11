# Why Fourier determinacy decays and how to correct it

The audit replayed 6,480 original baseline rows and evaluated 30 fresh G0–G10 cells. All fresh full-arm routes were certified at every generation: **yes**.

![Mechanism and correction across the modulus ladder](figures/09_FOURIER_DECAY_CORRECTION.png)

## Mechanism

A valid preferred phase at frequency k peaks at the true residue y. For a competing residue y+d, its clean deficit is the preferred weight times 2 sin²(πkd/p). The nearest phase bin has deficit proportional to p⁻². Multiplication by k permutes the residue field, so neighboring phases need not be neighboring numerical residues. The alternative-mode advantage at the observed wrong winner accounted for every preferred-mode deficit in the archive. Uniformly scaling uncorrected logits left every winning answer unchanged.

The next table counts wrong winning answers only when the original student already ranked the founder channel first. It uses the partially redundant setting.

| Modulus | Wrong answers | Adjacent preferred phase | Within three preferred phase bins | Adjacent numerical residue |
|---:|---:|---:|---:|---:|
| 61 | 3,292 | 45.0% | 86.9% | 8.1% |
| 127 | 3,477 | 61.1% | 96.8% | 2.2% |
| 251 | 4,890 | 58.4% | 86.8% | 2.2% |
| 499 | 5,757 | 52.2% | 80.5% | 5.1% |
| 997 | 7,020 | 39.5% | 61.1% | 10.0% |

## Correction and controls

The decoder uses the selected channel's discrete geometry to limit the total weight of the other channels. If g = 2 sin²(π/p), the total other-channel mass is at most g/[2(2 + g)]. The true score then wins by at least g/2 over any other residue, even when each alternative phase is adversarial. Dividing by g gives a constant lower bound of 0.5 in normalized logit units. All alternative channels remain positive and retain their relative weights.

The table shows G10 exact phase following with partially reliable alternatives. The diagnostic oracle sets the reference for a correct route. The student- and teacher-selector caps use their learned states.

| Cohort | Modulus | Original | Fixed sharpening | Student cap | Teacher cap | Oracle cap |
|---|---:|---:|---:|---:|---:|---:|
| archive | 61 | 46.5% | 50.8% | 78.1% | 86.3% | 100.0% |
| archive | 127 | 55.7% | 79.2% | 94.4% | 91.7% | 100.0% |
| archive | 251 | 39.3% | 72.3% | 94.4% | 86.2% | 100.0% |
| archive | 499 | 32.8% | 58.8% | 94.4% | 91.7% | 100.0% |
| archive | 997 | 29.0% | 49.3% | 97.2% | 94.5% | 100.0% |
| fresh | 61 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| fresh | 127 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| fresh | 251 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| fresh | 499 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| fresh | 997 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Learning and inheritance

The fresh run uses G0 phase-reliability calibration, then learns recursively with founder-blind feedback. The current teacher selects its channel at inference. The route coordinates remain updateable. The arithmetic feedback path retains the old smooth training objective.

| Modulus | Fresh G0 route matches | Fresh G10 route matches | Fresh G10 parent-blind matches |
|---:|---:|---:|---:|
| 61 | 6/6 | 6/6 | 1/6 |
| 127 | 6/6 | 6/6 | 1/6 |
| 251 | 6/6 | 6/6 | 1/6 |
| 499 | 6/6 | 6/6 | 1/6 |
| 997 | 6/6 | 6/6 | 1/6 |

G0 calibration alone made the fresh unperturbed readouts accurate. Those baseline margins still shrank with p. The archived interventions and controlled leakage below isolate the contribution of the cap.

## Constructive worst-case tests

The audit constructed an alternative phase vector that attains the exact worst competing score for each readout. It verified that score directly with the model's logits. For fresh models, the controlled leakage conditions redistribute a fixed mass to alternative channels in proportion to their learned weights. The selected branch and its valid input phase are held fixed.

| Cohort | Alternative mass | Baseline wrong winners | Corrected minimum normalized gap |
|---|---:|---:|---:|
| archive | Learned | 139/162 | 0.522159 |
| fresh | Learned | 0/30 | 0.996903 |
| fresh | 0.1% | 19/30 | 0.590937 |
| fresh | 1.0% | 29/30 | 0.545610 |

Stress coverage included all six modes at seven primes through 4001. The smallest exact normalized gap was 0.575518. The smallest observed gap in the stress examples was 0.620893.

For preferred angular error η, the worst pure-phase gap becomes 2 sin(π/p) sin(π/p − |η|). If |η| ≤ π/(4p), concavity of sine preserves at least three quarters of the pure gap. Combining this with the same alternate mass cap leaves a normalized gap of at least 0.25. The separate noise audit checked 84 conditions; its smallest measured gap was 0.325628. Beyond half a bin, a pure mode itself can choose the wrong residue. The correction removes interference decay while the required phase precision still scales as 1/p.

The guarantee assumes the model selects a channel with a valid arithmetic phase. It gives deterministic robustness to interference from other channels, even at unseen primes. A wrong selected channel can produce a confidently wrong residue. The experiment uses a supplied phase basis and does not test the emergence of Fourier circuits or probability calibration.

[Frozen protocol](../studies/FOURIER_CORRECTION.md)
