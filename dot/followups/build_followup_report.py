from pathlib import Path
d=Path('followups')
s=(d/'SUPPLEMENT_TEMPLATE.md').read_text(encoding='utf-8-sig')
tab=(d/'parity'/'RESULTS_TABLE.md').read_text(encoding='utf-8-sig').strip()
assert '45.83' in tab and '94.17' in tab
carrier="""### Why the choice of timing control changes the answer
An exploratory matched-cadence control kept a 30% blend in all four slots using a midpoint target, replacing one midpoint with A or B to estimate its slot effect. This raised the prediction to **+0.0266 [0.0153, 0.0374] nats**, leaving **+0.0203 [0.0039, 0.0374]** relative to this distinct background. A later blend gives only 70% weight to the predecessor: even a linear teacher-child response can attenuate an earlier pulse when later slots keep blending, but not when later slots are silent. The midpoint test therefore narrows the original gap without explaining it fully. The fully active A/B factorial, the closest test of the four-pulse treatment space, leaves no clear terminal causal degree-three contrast."""
s=s.replace('{{PARITY_TABLE}}',tab).replace('{{CARRIER}}',carrier)
assert '{{' not in s
(d/'Fourier_Inheritance_Two_Followup_Experiments.md').write_text(s,encoding='utf8')

