# Real-source future-attack auxiliary trial v113

## Outcome

Completed four fixed512update arms (2048new optimizer updates), both seeds17/29, from the common v106 expanded parent. No checkpoint selected or promoted. Adding future2/4/8attack pitch targets did not solve raw repetition: reserved96attack same24 remains8/60combined trajectories in both arms, while persistent cycles increase19/60to26/60. The60are two model seeds on the same30overlapping prefixes, not60independent pieces. One seed improves some32attack counts; reporting it alone would hide the other seed and the96attack failures. This rejects this tested configuration as an installation candidate, not every possible multi-horizon objective.

## Fixed protocol

- Same17400TRAIN rows, source groups, core starting weights and exact64old+64new batch schedules in both arms; continue source stream512..1024. Fresh independent AdamW lr.001, decay.01, total gradient clip1,512updates in each arm. Initial current-model validation is exact between native and auxiliary core; all old source decisions and21rollout trajectories per parent agree with archived parent before optimization.
- Added three linear training-only heads over the same48-dimensional GRU state. Targets are the genuine2nd,4th,8th following written attacks, relative to the currently observed last pitch. Inputs never contain future tokens, phrase labels, composer IDs or source lookup. Missing adjacent TRAIN links are masked; no examples are removed or replaced. The full target archive is hashed and independently rebuilt via sorted source-position chains.
- Available labels: 17345at2,17235at4,17015at8. Validation rows and all six permanently reserved v112 works are excluded from optimization and target lookup. Legitimate source repeats remain legitimate targets, including interval0.
- Control uses original pitch CE +.3role CE +.3duration CE +.3wait CE. Treatment adds.3times mean CE across the available horizon heads. Both begin with identical complete tensors. Auxiliary gradients affect the shared representation and total clipping; this tests the whole objective package, not exclusive causal attribution to one gradient component.
- Export original29675parameter core only. Training auxiliary heads and source target lookup are absent at inference. Original four heads, raw argmax, causal clock, physical MIDI bounds and last64event context are unchanged. No output penalty, forced direction, repetition cap, reranking, repair or sampling retry.

## All fixed results

| Seed / arm | Old source pitch top1 | Old96 same24 | Old96 cycles | Reserved32 same24 | Reserved32 cycles | Reserved96 same24 | Reserved96 cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 / control | 25.10% | 1/21 | 5/21 | 4/30 | 5/30 | 4/30 | 6/30 |
| 17 / future | 25.10% | 1/21 | 6/21 | 3/30 | 3/30 | 4/30 | 6/30 |
| 29 / control | 26.00% | 1/21 | 6/21 | 4/30 | 5/30 | 4/30 | 13/30 |
| 29 / future | 25.46% | 1/21 | 6/21 | 4/30 | 6/30 | 4/30 | 20/30 |

Old96bound cases: control19/42, future17/42. Reserved96bound cases: control25/60, future26/60. All cases stopped on UNKNOWN: zero. Persistent cycles include periods2–8 spanning at least24attacks and can overlap same24. They are diagnostic counts, not a universal musical ban. All raw trajectories, per-work accuracy and separate duet/vocal domain results are in `reports/future-attacks-v113-training.json` and `future-attacks-v113-reserved-regression.json`.

The v112 set is reused regression, not fresh validation or new training data. It has six works/three collections, correlated prefixes, duet leads and originally accompanied vocal lines; not certified unaccompanied solo or broad cross-style evaluation. Frozen timing vocabulary still has31UNKNOWN durations and8UNKNOWN waits in1927source rows, as documented in v112; no evaluation-derived vocabulary was added. Top1 is agreement with one written continuation, not aesthetic quality. Lower auxiliary TRAIN loss is fitting evidence, not proof of good phrase development. No listening or ordinary-Mac full-request latency certification occurred.

## Verification and environment

446unit tests passed. Independent verification rebuilt all17400future-label rows, checked excluded groups, identical schedules/initialization, all optimizer counters, checkpoint/core equality, all core export validation metrics, and36cold saved-weight rollouts (12old+24reserved) with exact results. All four core weights plus full model/optimizer/RNG checkpoints are preserved. Check `reports/future-attacks-v113-verification.json`.

This execution workspace had no previous Python virtualenv; CPU Torch2.9.1 and pinned project dependencies were restored in an isolated research environment. The environment now uses Python3.12. A pre-optimizer check stopped because archived summed NLL differed by2.39e-8, despite identical current core/full metrics and all source decisions. The stopped preflight and log are retained; repeat uses1e-5NLL tolerance while requiring exact decisions, counts and raw trajectories. No optimizer had run in the stopped preflight.

An existing timing-vocabulary unit test assumed bit-identical GEMM output across different output shapes. Current CPU kernels differed by float32rounding. That test now verifies exact copied semantic weight/bias rows and bounds corresponding logit error at1e-7; unchanged pitch/role logits remain exact. No model implementation or prediction policy was relaxed. Initial failed test log and final446test log are retained, along with dependency freeze.

## Next research gate

Do not blindly continue this rejected arm or present extra epochs as a fix. The narrow future-pitch auxiliary can improve source-target fitting without stable self-fed continuation. Before another objective, audit real training phrase trajectories and model-generated context divergence, with source-supported musical structure and whole-work grouping; differences are hypotheses, not proof of a single cause. New source material must remain separate from both regression rosters, and any phrase-quality labels require notation or human evidence. Do not fabricate forced non-repetition targets for ambiguous altered contexts. Installed Studio and its weights remain unchanged; no installer.
