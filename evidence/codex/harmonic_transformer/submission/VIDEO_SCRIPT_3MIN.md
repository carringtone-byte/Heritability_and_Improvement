# Three-minute video script

Narrate in English in your own voice. Show the design first, then the measured figures. Read only the paragraphs under the timestamps.

## 0:00–0:40 · Question and model

When an AI system helps build its successor, which properties carry over? We built a small experiment where we can ask this question with exact labels and interventions. The task is adding two numbers modulo thirty-one. The model learns how to combine a shared cyclic encoding of both numbers. Fourier modes give us alternative ways to represent the same arithmetic. We trained paired founders while encouraging a different frequency in each. That creates a concrete computational preference that is separate from getting the right answer.

## 0:40–1:24 · Training channel and controls

Each successor starts with independently initialized weights and a fresh optimizer. It learns from the same clean examples as its matched controls. The only teacher signal in the reference arm is five probability distributions, a six-hundred-and-forty-byte packet once we include input identities and framing. The design includes hard choices, shuffled alternatives, and training without a teacher. The first-generation pilot ran the hard and no-teacher controls. We group operand pairs before splitting the data, so seeing two plus five cannot reveal the withheld example five plus two.

## 1:24–2:18 · What we measured

We measured accuracy, answer-relative logit spectra, and what happened when we removed Fourier-associated directions inside the network. The directions were estimated on training examples. We compared target-direction interventions with another Fourier mode and random directions on held-out examples.

G1 recent-parent versus hard-target spectral separation was +1.0530 (95% block interval +0.9828 to +1.1041; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target spectral separation was +0.6018 (95% block interval +0.5348 to +0.6804; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus shuffled-target spectral separation was +0.6086 (95% block interval +0.5349 to +0.6903; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target selective ablation contrast (nats) was +0.0102 (95% block interval +0.0078 to +0.0126; n=8; Holm-adjusted p=0.2344).



## 2:18–3:00 · Interpretation

G1 recent-parent versus hard-target spectral separation was +1.0530 (95% block interval +0.9828 to +1.1041; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target spectral separation was +0.6018 (95% block interval +0.5348 to +0.6804; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus shuffled-target spectral separation was +0.6086 (95% block interval +0.5349 to +0.6903; n=8; Holm-adjusted p=0.2344). G10 recent-parent versus hard-target selective ablation contrast (nats) was +0.0102 (95% block interval +0.0078 to +0.0126; n=8; Holm-adjusted p=0.2344). Output preferences and hidden computational dependence are distinct observations. The paired controls let us ask which could have come through the packet. The project includes a reproducible local workflow with seed manifests, independently evaluated checkpoints and run-level measurements. This makes the outcome auditable and sets up a direct follow-up when the arithmetic model and founder circuits meet the qualification criteria.
