# v130: one-step genuine-source target ranking

Two new512update ranking runs completed (1024new optimizer updates). The two matched CE controls reuse immutable v128plus_purcell checkpoints; **there are not four new runs**. No model is promoted or installed. All fixed milestones/seeds and failures remain.

## Reviewed prior work and narrow distinction

v18already used source-conditioned repeat-exit unlikelihood; v22trained repeat/change calibration; v32/v35compared whole24event source/generated trajectories with a weak source-preferred proxy, without resolving loops. Those are documented negative/mixed results, not untested ideas. This trial tests a standard one-step supervised ranking auxiliary on actual source contexts, not a claim that margins are a new invention or aesthetic supervision.

For every actual next-pitch target, exclude that correct class and identify the largest wrong valid-pitch logit. Add0.2×mean softplus(0.5+wrong−correct) to the unchanged four-head CE. All source positions participate, including true repeats. No repeat-count threshold or last-pitch-specific rule selects the auxiliary, no future source pitch is an input, and no generated state receives a made-up source answer. The helper exists only in training; raw argmax/physical MIDIbounds, architecture and inference computation remain unchanged.

Both seeds17/29start from the original v106expanded512parents with identical common TRAIN-only timing vocabulary. Same full-core AdamW lr.001 decay.01 clip1,512updates/checkpoints0,256,512. Each batch is32old+32horn+32complete+16old141repeat-tail+16Purcell in **both** arms. Common data/exposures/schedules, initialization, base loss and optimizer exactly match cached v128plus_purcell CE; only the auxiliary differs. Cache hashes and every source schedule/checkpoint are checked. No selection of a better seed, checkpoint or coefficient follows evaluation.

The protocol sampling/optimizer descriptive strings quote the v128baseline verbatim and include its old two-source-arm wording. Active v130data are only the plus_purcell branch for both arms, explicitly specified by control_scope and proved by schedule hashes. The separate metadata-clarification JSON records this interpretation and the active objectives; frozen protocol/checkpoint bytes and all computations were not rewritten. The auxiliary is an extra training penalty, not part of the quoted baseline CE description.

## Every nonzero milestone

| Seed/arm/update | Purcell long exits recognized /4 | True long repeats retained /2 | Old source exits /71 | Reserved source pitch | Same24 /30 | Cycles /30 | Directional24 /30 | Bounds /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17/ce_cached/256 | 0 | 2 | 3 | 28.70% | 10 | 13 | 17 | 16 |
| 17/ce_cached/512 | 0 | 2 | 35 | 28.07% | 7 | 16 | 19 | 18 |
| 17/ce_rank/256 | 0 | 2 | 6 | 28.70% | 10 | 13 | 17 | 16 |
| 17/ce_rank/512 | 0 | 2 | 24 | 28.65% | 7 | 14 | 20 | 20 |
| 29/ce_cached/256 | 0 | 2 | 4 | 28.39% | 7 | 12 | 23 | 23 |
| 29/ce_cached/512 | 0 | 2 | 17 | 28.75% | 5 | 11 | 20 | 20 |
| 29/ce_rank/256 | 0 | 2 | 6 | 28.39% | 7 | 12 | 22 | 21 |
| 29/ce_rank/512 | 0 | 2 | 23 | 28.39% | 3 | 7 | 20 | 20 |

At the predeclared final512point, same24is12/60cached CE vs10/60ranking; cycles27/60vs21/60; directional2439/60vs40/60; physical bounds38/60vs40/60. All60cases in both arms complete96attacks, with no unknown-timing stops.

All four critical genuine long-tail exits remain misclassified as repeat in both ranking finals. Both true long repeats remain correct. Exact long-source pitch agreement therefore remains2/6, and the narrow source-learning target is not achieved. Whole Purcell source pitch accuracy is75%for seed17ranking and76.19%for seed29ranking; this aggregate is not evidence that the missed exits were learned.

Paired final continuation analysis resolves3old same24cases, retains9and introduces1newcase, giving10total. Seed17has one resolution and one newly introduced failure; seed29has two resolutions and none new. Uninterrupted same24counts are identical, so rests do not explain this marginal difference. Do not select seed29or treat2fewer flags as musicality. Persistent-cycle counts may overlap same24.

These are repeatedly reused v112six-work/30prefix regression outputs, not independent test musicality or60independent compositions. Entire BoismortierOp40remains unused. Source labels are genuine published examples but not the only musically valid continuation of an arbitrary prefix. Ranking objectives can distort probability calibration, overfit source or increase concentration.

## Retention and verification

| Seed/arm | Exact old repeat-tail pitch | Other old TRAIN pitch | Horn TRAIN pitch | Complete TRAIN pitch | Old validation pitch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17/ce_cached | 66.67% | 49.67% | 39.11% | 32.98% | 25.34% |
| 17/ce_rank | 61.70% | 50.11% | 39.05% | 32.41% | 25.82% |
| 29/ce_cached | 57.45% | 49.79% | 38.31% | 31.55% | 25.22% |
| 29/ce_rank | 61.70% | 49.92% | 38.24% | 31.57% | 24.81% |

482unit tests pass. Four new loss tests check correct-class exclusion, true-repeat versus true-exit symmetric gradient direction, invariance to class renaming and malformed inputs. Independent verification uses a separately written ranking expression, replays each new256→512optimizer segment and matches final model/optimizer tensors exactly (512updates replayed). All new source metrics, actual source-pool decisions, raw diagnostics and schedules are checked;18cold96and6native32replays pass. Cached control points match their original report and previously verified report hash exactly. New and cached0weights and all source schedules match. No claim of new CEcontrol training or full first-half ranking replay is made.

All six new model snapshots/full optimizer/RNG states and all pre-existing controls remain archived. Studio, source data and inference are unchanged. No Mac latency, musicality or model-wide commercial clearance is asserted.

## Next gate

Do not tune the rank coefficient/margin or extend this budget against reused regressions as though a fix is established. Correct next-source ranking is still poor despite this added loss. Review source fit/representation and capacity evidence, including v101compact attention, v103anchor/adjacent encoding, v107history readout and v111GRU width, before choosing another comparison. A next proposal must explicitly differ from those tested packages, preserve initial-function/data/seed controls and ordinary-Mac memory/latency constraints, and report genuine-repeat retention plus all raw failure types. No forced turn, repeat cap, grouped decoder, fabricated generated label or favored-seed installation follows.
