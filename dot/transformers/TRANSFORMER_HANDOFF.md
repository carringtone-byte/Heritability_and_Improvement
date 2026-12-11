# Transformer handoff | 7 Dec UTC / 8 Dec Nairobi

- Location: RSI_dot/transformers, research/transformers, a Git worktree created from 227c188 in rsi3. Only this worktree was edited. Existing Codex branch on fixed harmonic features is a separate experiment.
- V1 locked held-out mod-31 arithmetic at 4,200 steps: 100%, 100%, 80%, 100%, 92%, mean 94.4%. Gate failed (mean at least 95%, each at least 90%). Preserve all five fits and the failed freeze. The initial pilot favored ReLU over square; ReLU delayed generalization was observed but slow seeds were not solved at the original budget.
- V2 candidate: same learned-embedding ReLU Transformer, increase budget alone to 9,000. Dev validation (not outer test) at roots 12113, 48121, 49109 using transformer_runs/dev_long_*. The development runs started in unified session 98069. Review devlong.log and never duplicate an active process. Advance to v2 independent confirmatory seeds only if development minimum 96% and mean 98% validation. V2 lock has fresh seed/split pairs not used in either the first freeze or development. No Fourier features or packet in the calibration.
- On v2 promotion use .\run_transformer_stage.ps1 -Stage gate -Version v2; then on a gate pass .\run_transformer_stage.ps1 -Stage dev -Version v2. Save log output. If development is incomplete and stale, resume individual commands given in devlong.log/here with python -B transformer_calibration.py --seed <12113/48121/49109> --split <602729/776119/776137 respectively> --steps 9000 --every 1000 --out transformer_runs/dev_long_<seed>. Retune only dev on failure, then fresh confirmatory seeds with new output. Do not promote the V1 data selectively.
- E1 seven-arm trainer is implemented and CPU-smoke tested (~4 steps, not scientific results). Three unit tests pass: optimized readout equals explicit attention, grouped split/packet membership, and entropy-preserving shuffle/founder projection. Use E1 one-hop development before sealing the five-root/ten-generation E1 config. E1 may require a packet strength and/or founder calibration even after the hard-only arithmetic gate is satisfied.
- Standing continuation: resume the replication ladder in order, with controls and weights, until complete. Do not upload raw weights or share externally. Local report and activity updates only.

## Update 22:52 UTC
- V2 passed 97.6% mean / 92% min; all 45 checkpoints verified with zero delta. See TRANSFORMER_CALIBRATION_RESULTS.md.
- The one-hop E1 dev run is active in unified session 17368 with exclusive stage lock and transformer_runs/e1_dev.log. After completion use analyze_transformer_e1.py dev; next validate both founders and hard/live children, then freeze and launch the five-root 10-generation stage. Use -Version v2 on all E1 stage commands.

## E1 pilot note at 23:01 UTC
- 0.45-dose one-hop development already shows both founders at 100% (causal signed about +1.70/+1.72 nats), hard-only child 98%, mode-1 soft 14%, mode-7 soft 96%, shuffle1 88%, shuffle7 8%. These are development validation, not held-out confirmation. A high spectral score can coexist with broken arithmetic and is not a success. Do not lock 0.45 as the only confirmatory condition.
- After original E1 dev is complete, launch a dose-0.05 development run (same seed and 9000 steps) via .\run_transformer_stage.ps1 -Stage dev -Version v2 -Tag low05 -PacketWeight 0.05 and log to transformer_runs/e1_dev_low05.log. Keep full original-dose results. If lower dose is competent but erases the signal, test a dose ramp or late packet using -WarmFraction (preserving matched timing across arms). Choose based on dev alone; retain a high-dose negative control or include the original-dose comparison explicitly. Locked runs should use full roster with negative results allowed, not cherry-pick good seeds.
- Prepare a distinct five-root E1 lock with untouched splits; use -Stage locked -Version v2, verify, then proceed with recipe/teaching experiments. Record any deviations from original protocol.

## Update 23:05 UTC
- Original 0.45-dose E1 dev complete, all 9 checkpoints hash-verified. Paired spectral effect +0.35494, causal effect -0.42293 nats, hard-only validation 98%, weakest live successor 14%. This is a single development root; no positive causal inheritance claim.
- Low 0.05-dose dev is now active in session 21855; inspect transformer_runs/e1_dev_low05.log and check exclusive lock in transformer_runs/transformer_runner.lock before any restart. Results at transformer_runs/e1_dev_low05/result.json. Use matched score and arithmetic, not spectral cosmetics, when choosing what to lock.

## Update 23:20 UTC
- Low05 development verified 9 hashes. Live accuracy 100%/92%, shuffle 100%/98%, hard 94%; live-vs-shuffle signed effects +0.36485 spectral and +2.70655 nats causal, one dev root. No sustained result yet.
- Frozen E1 at commit 15f43e5: transformer_e1_lock.json SHA-256 8136DA91290C5903E6CB03E22DD5E626C56FD6899DA3955C2E523BD58A2EBD0E. Five roots, 10 generations, all 7 arms, 9000 steps, .05 dose. Started locked -Version v2 session 12429. See transformer_runs/e1_locked.log, transformer_runs/e1_locked/<root> and exclusive runner lock. When stale & free, rerun same command; it skips completed weights and verifies incoming targets. After completion run analyze_transformer_e1.py locked (launcher was chained in initial session). At ~100s per child all 350 children are a long campaign; do not confuse partial checkpoints with a sustained result or change the lock.

## 8 December 03:16 UTC continuation

The locked E1 at 125/360 was resumed following a session interruption; the
first root is complete and the second has seven full generations. Report no
held-out effect until the 360-file roster closes. Run
`python -B audit_transformer_e1_progress.py` for a counts-only check and
`python -B audit_transformer_e1_progress.py --verify` after the result JSON
closes. The locked config hash is unchanged. Use the existing runner lock
and do not overlap runs on the GPU.

E2 has not run scientifically. The smoke paths for
`calibrate_transformer_e2.py --smoke`, `run_transformer_e2.py smoke`, and
`analyze_transformer_e2.py smoke` passed, including 58 distinct checkpoint
hashes (2 founders + 40 round candidates + 16 factorial fits), and the
candidate resume/proposal unit tests pass. After E1 finishes, perform its
full audit, then run `calibrate_transformer_e2.py` without --smoke under
exclusive GPU access. Commit the E2 manifest only after the independent dev
calibration and before any locked evaluation. E2 Stage 0 config differs
from E1's final fitting budget as described in the E2 development plan.
No E2 benchmark, blend sweep, scaling, or RSI result should be inferred
from these smoke checks.

## 8 December: mod 31 closed, scaling moved ahead of E2

The user asked for the exhaustive mod-31 report and immediate scaling
(31, 61, 127, 251, 499, 997) before returning to recipe/blend/RSI stages.
E1 closed at 10:33 UTC. All 360 hashes and all five roots verified.
At G10 live-minus-shuffle was +0.375 spectral and +3.376 nats causal,
positive in all paired blocks on both. Founder gates passed 5/5.
Live G10 mean accuracy 93.4%; seven of ten cleared 90%; minimum 84%.
The full gate failed on accuracy. There was no clear live-vs-replay advantage.
Report and evidence in transformer_runs/e1_mod31_report; already sent
to Carringtone in PDF and Markdown with evidence ZIP at 10:48 UTC.

Mod-61 mode-blind calibration started at 10:48 UTC using the common
exclusive lock, session 46173, log transformer_runs/scaling_p61_dev.log.
Outputs scaling_p61_dev/{621107,621137,621151}, with fit-level result.json;
three development roots, 3000-step checkpoints up to 18000, batch 512,
same d96 ReLU. Check log, checkpoint ages and lock before restarting:
  & .\run_transformer_scale_dev.ps1 *>&1 | Tee-Object -FilePath transformer_runs/scaling_p61_dev.log -Append
No larger held-out scores exist. Choose the common horizon strictly via
dev (.95 mean and .90 minimum goal; report a censored run if needed),
then confirm competence on new roots and calibrate founders and children
separately on dev before locking propagation. Keep seven arms, frozen
replay and matched wrong-class permutation controls. E2 is queued.

## 8 Dec scaling and hard-control handoff

- Mod31 original report was delivered. Correction disclosed in ChatGPT: original hard uses one-hot at G1, exact own soft predecessor at G2–G10. Audit audit_mod31_frozen_packet_provenance.py verified all 350 original child scores and incoming packet identities. Live, shuffle, replay and primary gate unchanged.
- Next free GPU slot after p61 decay: start run_transformer_mod31_hard_correction.ps1 (session with tee to transformer_runs/e1_mod31_hard_correction.log). Preserves original models, exactly retrains 45 and verifies 5 existing G1. At closure run report_transformer_mod31.py for a separately versioned corrected report under e1_mod31_report_corrected; render/inspect PDF, assemble evidence ZIP with correction and original JSON/hash provenance, upload and send as superseding edition. Do not reissue incorrect report.
- P61 3000-update G1 pilot failed gate despite positive paired markers. Current p61_dev_decay job session 30912, output e1_scale_p61_dev_decay; command run_transformer_e1_scale_dev.ps1 -Stage p61_dev_decay. Complete and audit before using any settings, with frozen gate in TRANSFORMER_SCALING_PROTOCOL.md. First pair of decay founders scored 100% on dev; full lineage result pending. Check common lock, don't double-launch. Large wall timer jump observed in the log: do not use those times for a compute-law estimate without checking actual timing.
- Scaling hard fixed after G1 pilots; smoke_v2 and old G1 p61 pilot both audited. Next implement scaled confirmation manifest and separate --test evaluation after complete train; never use the old hard smoke as evidence. If p61 pilots gate failed, diagnose arithmetic vs preference, do not call failure successful inheritance. Larger planned moduli 127,251,499,997 remain pending.


## 8 Dec, 12:17 UTC confirmation handoff

- Interim corrected mod31 + mod61 report sent as Sentinel_b3f671cbf98c8191a03d636aff71856f (PDF libfile_822c59c8b2a88191b35ccf37f6f0d514, MD libfile_b5e513c8d22481919800cd772c09a6d7, ZIP libfile_fcda29c1df108191b4997ccfdcec1cfe). No need to resend. First five hard-arm replacements were saving; active shell session 80287 (check lock). Do not interrupt or launch CUDA concurrently. Correction takes roughly 85 s/model and has 45 replacement models. Preserve all old and new weights.
- New p61 decay lead-in audited and gate passed, both paired endpoints positive, all four live >=92.06%, but one k7 child has positive (wrong sign) raw causal difference +3.29122. No mod61 held-out run yet.
- Frozen p61 confirmation files transformer_e1_scale_p61_lock.json, run_transformer_e1_scale_confirm.ps1, analyze_transformer_e1_scale.py. Start when hard rerun frees lock, with tee to transformer_runs/e1_scale_p61_confirm.log. Confirmatory training writes validation only; audit separate CPU full-roster before CUDA held-out scoring. Joint G10 gates in TRANSFORMER_SCALING_PROTOCOL.md. 216 planned models, 3 matched root blocks, 10 gens, all seven arms. Approx three hours if uninterrupted at pilot active wall speed; no firm ETA from clock jumps.

## 8 Dec, 18:47 UTC handoff

- Mod31 hard-control correction complete; 45 matched replacements, five original G1 controls and all 360 corrected-roster hashes verified. Corrected PDF, Markdown and evidence ZIP delivered (libfile_ca753480ca1c8191bc74173d11474541, libfile_b32bf8fda67c8191a52ce5b80ad4da5b, libfile_b83895fb0db881918c7ab9e770415916). G10 corrected hard accuracy 97.6%; live accuracy 93.4% with three lineages below the floor. No change to the primary live/shuffle result.
- Mod61 confirmation paused on request at 74 checkpoints and resumed on request in session 46176. Current 77/216; first seed block complete, second at G1. Exclusive lock held. Do not open held-out scores until the entire roster and packet audit pass. Scheduled checks are active.
- Mod127 mode-blind development gate is implemented and CPU-smoke-tested; run run_transformer_p127_dev.ps1 once the mod61 audit/scoring releases the shared lock. There are no mod127 experimental scores yet. Do not treat mod31 versus mod61 as a fixed-dose scale comparison.

## 8 Dec, 20:47 UTC handoff

- Mod61 finished: 216/216 weights saved and independently rehashed, exact teacher packets verified, held-out scored separately. See e1_scale_p61_confirm/{analysis,heldout_test,result,provenance_audit}.json. G10 founders/spectral/causal passed; arithmetic failed. Live mean 90.26%, paired spectral +.22734 and causal +8.594 nats vs shuffle. Both failed models have root 649243 (78.42%, 77.89%) and preserved marker sign. All six mode-specific live-minus-shuffle contrasts positive on both endpoints; replay comparison mixed. User informed in Sentinel_bf688fcb9f288191b1acd805c90b39bd. Do not repeat milestone. Full report and extra descriptive diagnostics pending.
- Mod127 arithmetic-only passed on validation at 6000 updates: 100%, 96.92%, 97.29%. Nine weights preserved. Frozen independent G1 two-root pilot launched in session 94710, e1_scale_p127_dev, run_transformer_e1_p127_dev.ps1 with tee; manifest verified. Expected 18 weights and audit JSON, no test scores. Check same lock and resume if incomplete. Evaluate frozen gate in TRANSFORMER_SCALING_PROTOCOL.md before confirmatory run. If a founder or arithmetic floor fails, diagnose and record before changing any schedule; preserve pilot. All larger moduli remain pending.

## 8 Dec, 21:47 UTC handoff

- Mod127 6k intervention lead-in complete and audited (18 weights). 3/4 live G1 models below 90% validation arithmetic, minimum 59.66%, both founders per pair at 100%, hard/shuffle >=96.92%, both paired Fourier contrasts positive. No test scoring. Logged and froze 12k disjoint development pilot 6ff2a63, session 29836. Verified 17/18 at 21:47 UTC with lock busy; original weights intact. All four 12k live observed validation scores clear 90%, but one k7 founder is at 1.35% despite near-pure spectral marker, so the joint gate cannot pass. Wait until full audit. Diagnose that founder's phase/margins from saved validation data before locking a separate founder-budget pilot; don't drop the seed or conflate pure frequency with correct phase.
- Fresh mod61 exploratory G10 CPU diagnostic (2ea6ab1) rehashed 21 weights and matched held-out top-1 counts before inference. Result e1_scale_p61_confirm/exploratory_g10_answer_level.json. In paired low-accuracy live models at root 649243, removing target embedding frequency dropped correct from 149 and 148 of 190 to 3 and 7. In contrast, retaining only target OUTPUT harmonic achieved 15 and 28 of 190. Errors predominantly first neighbors in inherited phase: k1 34/41 at offsets +/-1; k7 36/42 at offsets +/-26 (7*26=-1 mod61). This strongly distinguishes circuit dependence and preference geometry from single-output-mode sufficiency. Post hoc; no retuning on held-out data. Integrate into mod61 report with compare-against-control counts and full six rows.

## 9 Dec, 00:17 UTC handoff

- Final audited mod61 PDF / MD / evidence ZIP sent in Sentinel_ec7e8c69e1208191a8b619082e4eea16 (library IDs libfile_45c5d16fd22c819197838897cfa5a594, libfile_171a744ad4988191ab7acab689198bea, libfile_3884d2ef7a308191be3d7b45f59fd9d8). No resend needed.
- Mod127 12k pilot audited; all four live G1 validation >=91.51%; one founder 11/813 with diffuse phase, not fixed shift. Matched founder WD .1 vs 1.0 corrected that founder to 813/813, all four rehashed. Independent split-WD pilot (0b9a385) audited: all four founders 813/813 and both paired contrasts positive, but root 759181 k7 live accuracy 61.62%, hard 99.75%. Do not call G1 passed.
- Matched half-dose (packet .025 vs .05) reuses exactly the two audited split-WD founder pairs, initializations, split and wrong-answer permutations. Session 31167 in transformer_runs/e1_scale_p127_dev_half_dose, run_transformer_p127_half_dose.ps1. First three of ten weights saved at 00:17 UTC, common lock BUSY. First root both live >94%, second root not yet observed. At completion check saved result and weights; compute mode-resolved signed live-minus-shuffle spectral and causal differences plus original-to-half accuracy shifts. If joint gate passes, move to independent half-dose lead-in using same founder/child WD and 12k. Otherwise record low-dose outcome and advance mode-blind mod251 baseline via run_transformer_p251_dev.ps1 with tee to transformer_runs/scaling_p251_dev_6k.log. No simultaneous CUDA jobs.

## 9 Dec, 10:17 UTC handoff

- Fixed-dose arithmetic curve (three seeds per modulus, 6k updates, 512 replacement draws per update): p31 96.00%, p61 100.00%, p127 98.07%, p251 69.99%, p499 2.48%, p997 0.068% validation. All 54 snapshots hashed; report and seed rows in transformer_runs/arithmetic_scaling_report. This is not an equal-FLOP scaling law. Mod127 independent G1 half-dose replication missed the 90% floor in both mode-1 lineages, so no G10; mod251 missed arithmetic readiness even at 12k, no larger inheritance runs.
- E2, mod31, frozen in c078943: bounded non-learned recipe search, eight paired seed blocks, five arms, two modes, ten rounds, 2,000 weight artifacts including the factorial swap controls. Run directory transformer_runs/e2_search_locked. No held-out test accessed. User paused at 610 weights at 09:17 UTC and requested resumption at 10:01 UTC. Training verified resumed via run_transformer_e2_locked.ps1, session 29028, with 664 checkpoints at 10:17 and shared lock held. Automatic checks were reenabled. Preserve all checkpoints; resume the same frozen runner only if stopped and user has not paused.
- Independent CPU replay via audit_transformer_e2_provenance.py (db20955) checks the recipe, inherited soft targets, weights, validation statistics, promotion, and factorial assignment. Smoke passed and a corrupted packet with an updated hash was rejected. Partial audit passed on 402 weights before pause. Once search.json and full roster exist, run the full provenance replay (locked without --prefix) first, then the held-out audit in run_transformer_e2.py, and finally analyze_transformer_e2.py. Do not interpret E2 as a learned updater or as proof of RSI.

### 2026-12-09 12:47 UTC: budgeted continuation

E2 four-root pilot active under the shared lock, 939/1,000 checkpoints at check. No held-out result opened. E3 paired design frozen in 7191633, with CPU smoke and exact matched endpoint/withdrawal checks passed. Uses 3 archived mod31 roots in fixed order, 6 live fractions, mode swap, withdrawal and two matched repair controls. Start only after E2 closes its GPU lock. Full scale remains deferred for paper.

### 2026-12-09 13:19 UTC: four-root E2 closed and audited

E2 1,000/1,000: independent training-logit and packet replay passed (max errors 0.00024414 and 0.0000002384), all hashes verified. Adaptive G1 54.82%, G10 60.36%, gain +5.54 pp (paired four-root descriptive 95% bootstrap -10.71 to +21.79 pp); adaptive versus global-random at G10 -7.14 pp (-29.82 to +14.82), frozen-search +11.96 pp (-5.54 to +21.79). Adaptive 6/8 passed both marker checks. Original eight-root gate not evaluated. Factorial teacher change alone, averaged across recipe and packet factors: +19.11 pp (+15.77 to +24.85), signed spectral -0.58086, causal -2.66758 nats, both negative in the descriptive intervals. Hyperparameter factor +23.33 pp with causal -1.71772 nats. Short-budget, higher-dose pilot not a substitute for the competent E1 setting. Source transformer_runs/e2_sixhour_pilot/analysis.json. Informed CK of the tradeoff in chat.

E3 launched under common lock in unified session 23154 after E2 closed. First of up to 72 E3 weight checkpoints verified written (~84 s first fit); the 95-minute ceiling may censor final paired block. E5 code and fixed design staged after real fit-bank CPU smoke (68 verified artifacts, 4 steps) and synthetic updater smoke. Neither E5 training nor held-out scoring has started.

### 2026-12-09 13:47 UTC: same-budget frontiers

E3 active, 21 of up to 72 checked, first paired block not closed. Do not open test before training closes. E4 plots and root-level CSV/JSON under transformer_runs/sixhour_e4. The four-root E2 point-estimate frontier (arithmetic, signed spectral, signed ablation) contains global random, frozen search and fixed; adaptive and local random are dominated by global random on these means. Adaptive appears on 25.38% of root bootstrap frontiers; shares describe sample instability, not posterior probabilities. Keep same-budget E2 comparison and 9000-step E1/E3 panels separate. Factorial cells are ordered as hyperparameters, row IDs, teacher; bootstrap resamples roots, not modes or replicas. Six-modulus figure shows arithmetic competence and normalized loss relative to uniform at three frozen budgets, not inheritance or equal-FLOP scaling.

### 2026-12-09 19:28 UTC: resumed per CK

E3 had finished 48 fits in two paired blocks; prospectively capped before root 470021. Independent CPU packet replay, held-out scoring and all 48 endpoint hashes passed. Live-only 94.0% accuracy and 1.499 nats signed deletion effect; 70% live blend 97.0% and 3.109 nats, with weaker spectral preference. When withdrawn and not repaired, 95.0% accuracy with near-zero signed preference; correct-founder repair 83.5%, +0.165 spectral and +1.793 nats causal, versus wrong-answer-shuffled-founder repair 76.5%, -0.001 spectral and -0.188 nats causal. Did not restore arithmetic jointly in every lineage. Only two roots, no dose selection or confirmatory claim. Source e3_sixhour/analysis.json; similar-cost frontiers in sixhour_e4. E5 launched in session 90866 after GPU lock freed; scheduled follow-up back on. Original eight-root E2 and full scaling remain deferred.

### 2026-12-09 20:17 UTC: report staged while E5 trains

E5 184/340 at scheduled check, 191 at report layout smoke, shared GPU lock held; no duplicate launch and no test opened. Source report and scripts committed in 9c76acc and e53244c. After E5 training ends, run the frozen bank audit, updater policy and updater score (in that order), then inventory_transformer_sixhour.py --final, report_transformer_sixhour.py, render_transformer_sixhour.py. PDF/MD/evidence ZIP are generated under transformer_runs/sixhour_final_report. The 5-page E1-E4 layout smoke is separate and not a deliverable. Verify final PDF/figures and evidence rehash before delivery; use Library file attachments. Report paired E5 results and avoid claiming open-ended RSI even if G10 beats its frozen initialization. User authorized full-scale follow-up only in the paper stage.


### 2026-12-09 21:03 UTC: capped pilot complete

E5 closed all five paired blocks, 340 training weights, 92.98 logged fit minutes. CPU replay and SHA audit passed before freezing G0/G10 policies. Scored once on 80 assessment replica-B fits; independent root n=5. Expected G0/G10 accuracy 25.96% / 28.79%, difference +2.83 pp (root bootstrap +0.96 to +5.26 pp), five positive roots. Utility delta +0.02262 [0.00767, 0.04207]. Shuffled G10 accuracy 26.04%; all four arms have 100% threshold-marker retention. Accuracy drives all utility gain; even best individual assessment fit was 85.71%; no competent-regime or general RSI claim. Mean continuous signed spectrum and deletion effects modestly decreased with intervals crossing zero. Analysis frozen in e5_sixhour_bank/analysis.json. All 11 updater weights verified. Inventory covers 2,277 relative paths including archive aliases. Delivered PDF, Markdown and evidence ZIP in Sentinel_fe785762bdac8191ae57155572686e5e. Watcher disabled and verified paused; no further runs until requested. Full scaling remains deferred to the paper.


### 2026-12-09 21:15 UTC: fresh dose-duration diagnostic launched

CK approved the bounded mod-31 test, 40-60 minute estimate, no scaling or next-generation reruns. Frozen f72b3e2, smoke validated 17 checkpoints. CUDA runner unified session 83419; exclusive shared and experiment locks; log transformer_runs/p31_dose_duration.log. New directory 85 snapshots over five fresh roots (10 founders and 25 fresh child trajectories at 3 steps). Never duplicate or restart on later pause. Watch 6b19c4f816448191ac73c3c25c73ebc0, first 21:46 UTC, linked to existing Transformer activity. After close run transformer_p31_dose_duration.py audit then score, followed by report_transformer_p31_dose_duration.py. If already scored, reuse heldout.json; never reopen during training. Add concise empirical interpretation to final delivery. Save all checkpoints and disable watcher once delivered.


### 2026-12-09 21:48 UTC: dose-duration diagnostic complete

No further training authorized. All 85 artifacts audited (max CPU/GPU replay logit diff 6.1e-05), held-out scored once. Active fit 24.9 minutes. No/light/heavy means at 2700: 56.57/30.71/27.71%; at 9000: 98.57/79.14/36.71%. 9000 joint arithmetic and marker light 5/10, heavy 0/10; heavy marker 9/10. Heavy minus no -61.86 pp [-74.86,-43.00] descriptive paired interval. Light minus no -19.43 [-41.29,-4.00]. Heavy residual margin -3.71 vs light +2.17. Recommend fresh, matched delayed light dose vs continuous and shuffle controls only if requested. Margin decomposition is not a training mechanism proof. Stored in transformer_runs/p31_dose_duration; report, figure, evidence sent in Sentinel_5b2362f688e08191be0f312ff18de47b. Watch 6b19c4f816448191ac73c3c25c73ebc0 confirmed paused; scaling deferred.


### 2026-12-09 22:07 UTC: packet timing test started

CK authorized the bounded continuation. Frozen cd28b0a, CPU full-pipeline smoke verified 14 test fixtures. New run transformer_runs/p31_packet_timing and log p31_packet_timing.log, session 79250. Five fresh roots, 70 total weight saves planned. Late vs early matches 3600 light packet updates; comparator continuous, no packet and late with shuffled wrong-answer probabilities. Practical late schedule forks exact weights and optimizer at 5400. Watch 6b19d1157c7c8191884c7ebf6b7f6d0c first 22:37 UTC. On completion verify locks free, run transformer_p31_packet_timing.py audit then score only after valid audit, then report_transformer_p31_packet_timing.py. Report arithmetic and paired marker results without claiming retention across generations. Full scaling still deferred. Never resume on later pause.


### 2026-12-09 22:38 UTC: bounded packet timing test complete

All 70 snapshots retained in transformer_runs/p31_packet_timing and verified before the one-time held-out score (max training-logit replay error 5.34e-05; 28.2 minutes active fit). 9,000 updates total and matched 3,600 packet updates: early 96.29%, late 65.71%, late-minus-early -30.57 pp, paired root bootstrap [-50.29,-10.86], negative for all five independent roots on accuracy and both Fourier contrasts. Continuous 95.71%, no packet 63.71% (five actual fits), late shuffled 54.71%. Joint passes early 5/10, continuous 7/10, late 2/10, late shuffled and no packet 0/10. Early residual margin improved from -3.255 to +5.036 logits after the packet was removed, a diagnostic not a causal circuit claim. One transmission, not a retention test. Report/figure/evidence delivered in Sentinel_5fbf3fc4e01c8191ab72b5bffe8a863a; watcher verified paused. No additional training or scaling launched.

### 2026-12-09 23:06 UTC: ten-generation p31 packet retention test launched
CK explicitly requested ten generations. Frozen protocol 35b22a8; CPU three-generation smoke passed all 46 checkpoint paths through train, audit and score; report smoke passed b3ccb10. Full CUDA runner session 5289, transformer_runs/p31_packet_g10.log, exclusive transformer_runner and p31_packet_g10_runner locks. Five new roots, modes 1 and 7, fresh child initialization every generation, early live vs continuous live, early founder replay, and early shuffled live. All 790 paths to be retained (390 distinct child models plus 10 founders, plus intermediate snapshots and G1 aliases). Watch 6b19deffdad881919b17727a9ae240e6 first 00:06 UTC; audit then score once and report at completion. No scaling or updater runs. No restart after a pause.

### 2026-12-10 00:40 UTC: G10 runner recovery
First root completed G4 (62/790 paths, 32 child endpoints). Both locks were free, with no Python traceback in initial log. Relaunched unchanged frozen PS1 in its own hidden PowerShell process PID 28216. Logs p31_packet_g10-resume-20261210-034035.log and matching .err.log. Both shared and local lock verified busy. Inspect newest resume logs as well as original; if a later pause, verify PID and timestamp and stop only this experiment process (and its training child if present); keep all weights. No test opened.

### 2026-12-10 12:33 UTC: ten-generation p31 packet retention test complete

All five roots finished under the frozen protocol. All 790 checkpoint paths and 400 child endpoint records were audited before the single held-out opening; all weights retained. Active fit time 5.53 hours. G10 early live: 98.71% held-out arithmetic, 0/10 both Fourier checks, 0/10 joint (down from 6/10 joint in G1). Continuous live: 89.00%, 7/10 Fourier, 5/10 joint. Early founder replay: 90.57%, 6/10 Fourier, 5/10 joint. Early shuffle: 89.71%, 0/10 Fourier, 0/10 joint. Early live minus shuffle +9.00 pp [+0.86,+22.00] across five independent root blocks, but without clear divergence on either Fourier margin. Continuous exposure changes dose as well as timing; founder replay is not live parent-to-child inheritance. Report, figure, and verified evidence ZIP in transformer_runs/p31_packet_g10, delivered in Sentinel_6cab844db858819193fdc374e3c54db6. Monitor disabled and verified paused. No further training or scaling was launched.

### 2026-12-10 12:49 UTC: G10 mechanistic diagnosis complete

Exploratory train/validation-only probes across all 790 audited paths; 410 single-operand interventions, 130 neuron-lesion records, 50 multi-band tests, and 120 short matched optimizer forks. G1 outgoing aligned packet signal 0.669 to 0.0063 after withdrawal, despite rising internal ablation margin. G2 founder replay improved both marker margins from identical initialization. Early-live G10 validation accuracy 98.0%; target input deletion 97.7%, strongest alternative deletion 17.4%, top-two frequency rotation redirected 86.7%. Continuous kept packet structure but only 1/10 target-dominant output harmonics. Short late forks did not clear the joint gate. Full report/figures/code and run evidence in transformer_runs/p31_packet_g10_interp, delivered Sentinel_435a9dd6c6848191bb0a7710b2864efc. Original weights and test artifacts unchanged. Next experiment, only if requested: decouple wrong-answer shape from confidence at initialization on fresh roots.

### 2026-12-10 13:01 UTC: mod-31 sentence-completion decoder G10 launched

CK authorized this experiment and asked whether it is interesting. Exact v4 recipe in TRANSFORMER_P31_SENTENCE_PROTOCOL.md, transformer_p31_sentence_decoder.py, run_transformer_p31_sentence_decoder.ps1. Word-level, single-block causal decoder, answers next English numeral word, no pos signal (commutative), trained from scratch, not general-purpose. Fresh roots 1030011/1030023/1030041/1030063/1030099, modes 1 and 7, transport, guided, codec, shuffled, 410 checkpoints, 3,300 updates each. Support is 62 pairs balanced by sum in three train templates. Transport is a designed channel: immediate parent spectrum selects mode, train-time numeric embedding projection and parent-derived aligned logit kernel transport. Distinguish from unguided codec. Dev-only v4 pilot root 1020007, mode 1 G2 new wording 98.6% arithmetic, 98.6% upstream predicted rotation, passed strong gate. No pilot test. Full branch run directory transformer_runs/p31_sentence_decoder_v4, log of same name, managed session 14174, locks transformer_runner and p31_sentence_decoder_runner. Watch 6b1aa28924d88191b024bc6a3bbf50fb at 13:30 UTC then every 30 min; resume unchanged if authorized and idle, verify 410 paths then audit, score once, generate report and send. Keep checkpoints locally and no scaling. Progress delivered Sentinel_d5f28cf8a960819184ef889993fff48c.

### 2026-12-10 14:20 UTC: sentence decoder paused at CK’s request

Disabled automation 6b1aa28924d88191b024bc6a3bbf50fb and interrupted exact launcher session 14174. Verified both locks free. Retained 235/410 checkpoints (82 + 82 + 71); roots 1030011 and 1030023 complete; 1030041 last checkpoint G09_k7_codec.pt, saved 14:19:53 UTC. Held-out unopened. Do not restart until CK asks.

Dec 10, 16:55 UTC: CK authorized resumption. Restarted unchanged v4 from 235/410 saved checkpoints, managed session 99199; watcher re-enabled. Held-out test remains sealed.

Dec 10, 18:02 UTC: sentence decoder v4 completed. All 410 weights retained and audited before one held-out score. Transport: 97.1% seen / 95.3% unseen accuracy; 9/10 seen / 8/10 unseen full causal passes; controls 0/10. Unseen target lexical rotation 98.5%, alternative lexical stable 100%, lexical deletion 2.1%. Report, figure and verified evidence ZIP delivered in Sentinel_8082a3c4cf888191a14430d1d535c4b9. No scaling or new training started.

### Transformer mechanism audit, 10 December, started 19:33 UTC
User authorized exhaustive interpretability across the Transformer section, majority time on decoder, in Sentinel_f0673bbaae548191adb823457b506011. No larger-modulus training or original held-out rescoring.
Research outputs in transformer_runs/transformer_full_interp. Numeric causal census analyzed 1288 saved checkpoints; supplemental ReLU gate borrowing and full validation class-rank summaries are complete. Decoder archived census is 410 models with 68815 condition-template rows, plus phase/radius/graft and continuous topological perturbations on 130 snapshots. Three original-validation-only GPU follow-ups: 50 architecture replays/lesions (session 25328), 50 parent channel replays/substitutions (session 27299), 40 phase persistence follow-throughs G11/G12 (session 46076). Last two are queued sequentially behind the shared Transformer lock and append logs; no original weights changed. Each writes atomic checksums and results separately. Monitor 6b1afff1d5cc81919e739d4111c993b6 starts 20:15 UTC for bounded completion. After verified totals 50/50/40, build report_transformer_full_interp_decoder.py and assemble_transformer_mechanistic_audit.py, validate outputs, attach MD/PDF/ZIP in the Dot chat, and mark completion. Do not publish fixture or smoke results.

Mechanistic audit completed December 10 at 20:19 UTC. All 140 matched decoder fork endpoints saved and original weights unchanged. 410 archived sentence and 1288 numeric checkpoints analyzed; no original held-out replay. The G12 phase-perturbation branch returned the specified shifted answer 97.5%; train-derived output repair restored true arithmetic to 95.7% (2.3% native; 0.0% reverse). Numeric p499 displaced shortlist under target edit 28.1% vs 2.0% norm-matched reverse. Verified 36-page MD/PDF and separate decoder/numeric ZIPs delivered in Sentinel_adf786f6149881919321f3d1849a35b2; combined hash-verified evidence ZIP also retained locally. Audit monitor disabled.

### 10 December, 20:29 UTC: complete Transformer master report
Delivered 91-page bookmarkable PDF and Markdown, 12 literature/evidence appendices and 30 figures, with SHA-256 source ledger/protocol/portable figures in companion ZIP. Output transformer_runs/transformer_program_master and ChatGPT message Sentinel_4ab0dadb1b10819181fe06017977030c. Synthesis covers numeric calibration, mod31/61/127 gates, E2/E3/E4/E5, packet timing and collapse, full written-sum transport and phase pulse/rescue. No new training or scoring. Paper experiment recommendations in section 9; no claim of independent full scaling or autonomous RSI.
