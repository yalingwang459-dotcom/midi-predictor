# v131: preserved GRU plus direct-prefix residual memory

Four512update runs completed (2048new optimizer updates), both seeds/all fixed0/256/512points retained. **Genuine source exits are learned by the history branch, but raw musical continuation remains unacceptable. No promotion or Studio update.**

## Prior evidence and the changed package

The original GRU already reads the observed prefix and compresses it into48hidden values; it is not a last-note-only predictor. v101tested a fresh one-layer32wide attention replacement with about29kparameters and failed. v107added one query pooling of the existing GRUstates and had tradeoffs; v111expanded GRUwidth128with a function-preserving start and also failed overall. Those are not untested ideas.

This comparison preserves the complete old GRU and adds a separate nonlinear branch over the original31embedded event features:31→96projection, two pre-LN4head self-attention/FF192residual blocks, fixed64sinusoidal positions scaled.1, and four zero-initialized96wide output heads. Logits from the original core and branch are summed as one trained network. There are no source files, retrieved phrases, musical lookup tables or extra rules in forward inference. All original parameters remain trainable.

The two variants have exactly210688trainable parameters, identical initial tensors and forward predictions. In `token`, branch attention is diagonal, so the last residual uses only the current event features and its within-window position. These features already include the preceding interval, role, duration, clock and register. In `history`, causal content attention can read the actual observed prefix. Both variants retain the original full-prefix GRU and use the same computations/tensor shapes.

Equal nominal parameter count is **not equal effective functional capacity**: token attention has one allowed key, so Q/Kscoring cannot alter active attention probabilities; weight decay can still alter those tensors. This is a history-access/connectivity package comparison, not universal causal proof of attention independent of representational capacity. The interpretation JSON binds this caveat to the unchanged frozen protocol.

## Controls, data and initial-function gate

Both original v106expanded512parents are semantically expanded into the same TRAIN-only vocabulary, including waits5and8from v127. The branch initializes with seed+131000and zero output heads; token/history tensor digests are identical per seed. Before any optimization, each variant checks bitwise original-core logit equality over all23774source rows (TRAIN+old validation), plus3original96prefix replays. All checks pass. No future source target, unknown global progress label or longer-than64window event is an input. Padding keys are excluded in both blocks; discarded padded queries retain a real key to avoid all-masked NaNs.

Every128batch is identical across variants:32old+32horn+32complete+16old141repeat-tail+16Purcell. Full shuffled passes carry tails; all source schedules reproduce v128plus_purcell exactly. Same source notes, rests, graces, groups and labels; fresh AdamW lr.001 decay.01 clip1and original pitch CE+.3other head CE. The v130ranking auxiliary is absent. No output sampling, repeat limit, forced exit, END, reranking, pitch-specific correction or source retrieval is added.

## All nonzero milestones

| Seed/mode/update | Exact long exits /4 | True long repeats retained /2 | Purcell source pitch | Old validation pitch | Same24 /30 | Cycles /30 | Directional24 /30 | Bounds /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17/token/256 | 0 | 2 | 75.60% | 25.82% | 1 | 6 | 21 | 19 |
| 17/token/512 | 0 | 2 | 79.76% | 25.52% | 3 | 9 | 7 | 6 |
| 17/history/256 | 2 | 2 | 82.14% | 24.33% | 1 | 4 | 21 | 19 |
| 17/history/512 | 4 | 2 | 92.26% | 22.95% | 1 | 8 | 18 | 16 |
| 29/token/256 | 0 | 2 | 77.38% | 25.34% | 5 | 8 | 22 | 16 |
| 29/token/512 | 2 | 2 | 82.74% | 26.12% | 1 | 3 | 15 | 7 |
| 29/history/256 | 2 | 2 | 81.55% | 24.33% | 6 | 6 | 23 | 19 |
| 29/history/512 | 4 | 2 | 91.67% | 23.31% | 3 | 6 | 20 | 21 |

At fixed512, **both history seeds match all4real long-tail exit pitches and both actual continued-repeat pitches**, including all four event-head attributes (6/6joint accuracy). Token finals match0/4and2/4actual exit pitches, while retaining2/2real repeats each. This is source-training fit on one Purcell piece, not8independent musical examples or generalization. It is a concrete source-learning gain; it does not mean the repeating product behavior is solved.

Matched raw96finals: token/history same244/60vs4/60; cycles12/60vs14/60; directional2422/60vs38/60; physical bounds13/60vs37/60. All60cases complete96in both variants with no unknown-timing stops.

Paired same24analysis resolves3token failures, retains1and introduces3newfailures under history: the unchanged aggregate count hides moved failures. Seed17improves3→1same24while seed29worsens1→3. History also introduces26boundary cases and resolves2relative to token. No favorable seed, early milestone or source-fit score is selected for deployment.

The frozen old plain-GRU reference (v128plus_purcell) has12/60same24,27/60cycles,39/60directional24and38/60bounds on the same schedule. Both new packages reduce some of those descriptive counts, but the comparison with plain GRU is not equal-parameter and cannot isolate history attention. The main parameter-matched token/history comparison has the large range-drift tradeoff above. Reused v112six-work outputs and old two-work validation are regression, not untouched evaluation or musicality approval. BoismortierOp40remains unqueried.

## Final source fit and retention

| Seed/mode | Other old TRAIN pitch | Horn TRAIN pitch | Complete TRAIN pitch | Purcell TRAIN pitch | Reserved source pitch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17/token | 50.33% | 39.65% | 33.36% | 79.76% | 28.80% |
| 17/history | 51.98% | 42.40% | 39.38% | 92.26% | 29.84% |
| 29/token | 49.94% | 38.82% | 33.00% | 82.74% | 31.60% |
| 29/history | 50.92% | 41.88% | 37.61% | 91.67% | 28.70% |

History fits the admitted source cohorts better, while old-validation source accuracy is lower than token for both seeds. This supports a source-fit/transfer tradeoff under this trial, not a sole data/model-size cause. The source-reference next pitch is not the only musically valid answer to an arbitrary generated context.

## Ordinary-hardware scope and verification

Each model has210688parameters (842752parameter bytes,0.80MiB); the full safetensors file is871728bytes(about0.83MiB). The pretraining2MiBparameter-storage cap passes. This is not a whole-process/app RAM measurement.

On this Linux x86_64CPU, one PyTorch thread, fixed64event tensor input,10warmups/50timed forwards per final model: median1.59–1.70ms, p951.85–2.20ms. These exclude encoding, IPC, startup, audio and the user Mac. No full-request500msor minimum-MacBookcertification is claimed, nor that tiny timing differences rank the two modes.

487unit tests pass, including5new structural checks: exact initial function and parameter match, real-history access difference, exclusion of changed padded pitch/role/numeric inputs after heads become nonzero, upstream learning after a zero-head start, and invalid contexts. Independent verification checks every model/optimizer archive and counter, parameter count, safetensors mode metadata, initial tensor copying, all512source schedules, source-pool decisions, all final source metrics, intermediate validation/source metrics, and all raw descriptive summaries.36cold original96and12native32replays match. No optimization steps were replayed by this architecture verifier; counter/hash checks and stated prediction replays must not be described as full training replay.

All twelve mode-specific checkpoints/full optimizer/RNGstates plus both common initial states are retained. Mode is explicit metadata because identical tensor layouts alone do not specify attention connectivity. No production routing, Studio binary, installer, source rewrite or background scheduler is changed. Existing rights/quarantines remain.

## Next gate

Investigate the complementary source-fit versus register-stability behavior before another architecture change. Direct history access learned the known source exits but did not dominate the matched control on raw generation. A prospective feature-combination or transfer comparison must be trained jointly as a single model with an explicit matched control; do not average/rerank these output candidates or install the successful seed. Preserve both seeds/all checkpoints and ordinary-hardware limits, and keep fresh reserved sources unused until an appropriate frozen generalization test is justified. Source memorization and fewer flags alone are not musicality.
