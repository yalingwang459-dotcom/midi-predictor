# v213 event-support audit and v214 own-forecast feedback trial, 2026-11-20

Both forecast-conditioned candidates fail acceptance. This stage adds no Studio pin, installer, runtime note correction or accompaniment-model improvement.

## Audit and prior-art decision

v109already tested learned pitch–duration coupling with negative outcomes; it was not repeated as a purported new fix. v213audits all latest v211dense/full-prefix trajectories from v212, both seeds and all27source cuts each, against the old6,049position TRAINpool. Of1,296generated events, only2pitch/onset-delta pairs and3pitch/duration/onset triples are absent from that pool's148pair and291triple types. Unconditional position-weighted pitch/onset mutual information is about0.09898nats. There are19overlapping events,10of them the first suggested event after the observed prefix.

Seen event combinations can form poor phrases; unseen combinations can be valid. Support is not conditional probability, aesthetic approval, proof of copying, or proof that joint modeling cannot help. It provides no direct evidence that unseen independent combinations are the dominant current failure. All audited traces, exact exceptional events and source hashes are retained. No tuple filter, source retrieval or repaired note is introduced.

v113/v192already tested genuine future-attack auxiliary supervision, stripped at inference. The next intervention is a conditional extension of that family: a model's OWN forecast distribution participates in its next-event readout. It is not an established remedy or an annotated phrase planner.

## Frozen matched v214 design

Both arms/seeds17and29start from their corresponding v203relative parent with the same shared19/15/24timing vocabulary. They have identical initial state tensors and53,586parameters. A shared255class head predicts pitch displacement after8actual future MIDIattacks. A255x16embedding and five16-to-native-output readouts are added; readouts start at zero, so both initial functions reproduce every parent sketch exactly.

- Constant-prior control: native event readouts receive the uniform average of the learned forecast embeddings, a trainable context-independent bias. Its forecast head still receives the same auxiliary supervision and updates shared memory.
- Conditioned arm: native event readouts receive the embedding average weighted by the model's OWN predicted forecast softmax. Event loss gradients can flow through that prediction. No true future label is substituted into this forward path at training or inference.

Both arms train ordinary five-head source CE plus0.25forecast CE. Labels are the real source pitch at indexi+8minus the current source pitch, masked when unavailable. Horizon8is fixed before training; it is not8beats, an annotated cadence or phrase boundary, a generated eight-note path, or a persistent committed landing point. Only the resulting single next-note suggestion is exposed by the unchanged raw five-head argmax codec. Actual source future notes never enter prediction input. A predicted displacement is a learned latent feature, not an instruction to force the next note or the eighth generated note to a specified pitch.

Each run gets512fresh AdamW updates at0.001,clip1,60queries balanced across the old five works, with identical source IDs/history lengths/labels. Only old6,049positions are optimized. Sittis scored for historically reused transfer, not optimized here; its previously TRAIN-derived timing classes are shared with ordinary controls. All Arbanremains excluded. There is no augmentation, negative invented trajectory label, repeat cap, reranking, forced turn, resampling or output correction.

Both conditioned seeds at fixed final512must pass unchanged generic failure/retention/minimum-benefit gates against their matched constant-prior final, own shared-vocabulary initial parent AND ordinary v206old-only final, plus zero direction12/constant-interval8sketch cases. The extra ordinary-control comparison prevents claiming improvement only over a worsening auxiliary-training arm. No preferred seed/checkpoint or post-result threshold change is used. Grieg119positions and the12sketches have been historically reused; these are not blind/cross-style/listening acceptance.

## Results

| Measurement | Constant17 | Conditioned17 | Constant29 | Conditioned29 |
| --- | ---: | ---: | ---: | ---: |
| Old full-source pitch accuracy |34.07%|34.29%|34.17%|34.20%|
| Old genuine-repeat accuracy |7.97%|7.97%|15.94%|15.94%|
| Development3/4-note pitch accuracy |15.97%|15.97%|15.97%|15.97%|
| Development pitch CE |3.0647|3.0739|2.9407|2.9525|
| Frozen direction12sketch cases |1|1|0|0|

All12sketches complete24acceptances per run; no same4,same8or alternating8flags occur on this roster. Both conditioned arms have worse development pitch CE than matched controls and fail initial-parent retention. Seed17retains a directional case; seed29also loses timing/repeat capability against ordinary continuation. Both fail the overall screen. Shared-auxiliary versus ordinary-parent differences cannot be attributed solely to the own-forecast readout.

Mechanism checks confirm that the new branch is active: final readout squared norms are roughly253and265for conditioned arms versus5.32and3.52for controls. Replacing own forecasts with uniform embeddings changes next-pitch modes on4/119four-note development queries in each conditioned seed, and0/119or3/119sixteen-note queries. Controls are identically invariant as designed. Actual horizon forecast accuracy is around9.82–11.61%on112covered development positions, with future CE near3.02–3.04. These are correlated source-next diagnostics, not evidence that one recorded future is the only valid composition or that musical planning was learned. Nonzero parameters or changed decisions are not effectiveness.

## Verification and preservation

Seventeen relevant forecast/batching/relative-input/gate tests pass. They establish initial parent equality, valid end-of-source masks, exact causal exclusion of future source pitches/metadata, consistent cached/batched outputs, gradients into the model's own forecast and embeddings, and a context-independent control branch.

Independent archive restoration reproduces every frozen sketch and all old/new full-source scores. It verifies protocol/data/parent/checkpoint/control hashes, every optimizer step counter at512, positive logged gradients, identical initial parameter states and parent functions, source generator equality with the ordinary control, independently recomputed gates and aggregate rejection. Forecast skill and branch ablation are recomputed separately using individual native caches and direct indexi+8labels instead of the training batch/label helper. There are2,048actual optimizer updates across four runs. Arban has zero model queries. Activity, local source fit and a new model component are not musicality or low-end Mac latency certification.

`research-archives/studio-forecast-v214/recoverable-v214.tar.gz` retains all four complete final model/optimizer/generator states, both original parents and the frozen protocol. Per-run/combined/mechanism/verification reports, v213source audit, causal model/tests and reproducible audit/training/verification scripts are preserved. The archive contains no corpus or user music. The completed-run guard reports zero new updates. These models are research artifacts and are not installed or distributed as an improvement.
