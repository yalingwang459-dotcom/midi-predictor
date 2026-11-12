# v143: source-conditioned timing and motion failures

Completed 2026-11-12. This is a diagnosis, **zero new optimizer updates**, no model promotion or Studio/installer update. It follows the rejected v142 timing-loss trial and the user's contour/rhythm feedback.

## Fixed audit

All four fixed final models (v140/v142, seeds17/29), all22101TRAIN positions,1673old validation positions and1927reused source positions. Each is evaluated with1/8/64visible notation events, capped at available source length. These are genuine source suffixes with reset first adjacent interval, preserved known clock and unchanged last anchor/successor labels. The next event is never a model input. No source target is attached to a generated history. Complete history is at most64events, not a complete score.

Transition groups are factual source annotations computed for evaluation: changed duration, positive intervening silence, reversal relative to the last two observed pitched attacks, repeated pitch and interval size. A reversal is not a cadence/phrase label or a rule that every input must obey. When visible history is shortened, source group membership remains defined by the original source row; it is not disclosed to inference. All source positions and seeds are retained, not selected favorable examples.

All raw predictions, original target indices, source-label probabilities and row membership are archived. UNKNOWN timing targets remain explicit in reports. The reused source set has31UNKNOWN duration labels in its847changed-duration cases and5UNKNOWN wait labels in103positive-wait cases; its exact-label agreement must not be called supported musical accuracy. The old validation subgroups below contain no UNKNOWN targets.

## Main findings

On old validation,306positions change written duration and47positions have positive intervening silence. All models predict no positive wait at all47silence positions with1/8/64contexts. This is already a failure on genuine source histories, before self-fed generation diverges. It does not prove there is only one cause of rollout degeneration.

Exact duration matches among306changed-duration source positions:

| Model | Seed | One visible event | Up to64events |
|---|---:|---:|---:|
| v140 suffix control | 17 | 18 (5.9%) | 119 (38.9%) |
| v140 suffix control | 29 | 18 (5.9%) | 119 (38.9%) |
| v142 timing weight | 17 | 48 (15.7%) | 126 (41.2%) |
| v142 timing weight | 29 | 18 (5.9%) | 130 (42.5%) |

Historical context is used in some conditional decisions; the model is not simply ignoring all history. On815old validation source reversals, v140exact next-pitch matches are137/140 with long context versus53/55with one event; source reversal-category recalls are516/503versus406/345. The exact source note is only one legitimate continuation, and neither source-match nor category recall is aesthetic approval. The clock is retained even for one-event contexts, so this is not a pitch-only task with all timing information removed.

TRAIN contains480positive waits across41canonical works,3303duration changes across46works and11037reversals across46works. Positive waits are concentrated in horn material (431/480); the largest single work has86. Actual v140/v142source exposure schedules contain1019/996positive waits in65536slots (about1.5%), not480/22101uniform sampling. TRAIN work count is not independent collection count or solo-phrase certification.

Old validation silence is itself narrow:46/47positions come from CPEBachWq132and1fromJSBachBWV1006family. Reused source silence spans6works with accompanied/duet material. These assays cannot certify cross-style performance. Raising timing weights improves some horn TRAINpause matches (seed17from24/431to57/431; seed29from1/431to28/431) but still gives0/47old validation pauses. Do not equate source memorization or an isolated subgroup improvement with musical phrase development.

## Decision and next training gate

The hypothesis that failures occur only after feeding generated notes back is rejected for these timing cases. Neither the audit nor class frequency proves that sampling alone will fix the model. Ordinary extra epochs, another blind timing-weight sweep, forced rests/leaps and runtime note repair are not justified.

Next optimization should test explicit exposure to genuine TRAIN duration-change and silence cases, with work coverage tracked and short-context/legitimate-repeat retention intact. Before running it, freeze exact strata/quotas, source-ID and context schedules, both common initial seeds and fixed endpoint; report the domain/prior shift introduced by sampling. Compare unchanged raw one-note decoding, all cold and long-prefix regressions, category precision as well as recall, and leave all existing validation/reserved works out of optimization. No withheld-source futures or invented musicality labels. Previously negative v138work balancing/v139contour replay must remain reported; they warn that oversampling can trade one collapse for another. A sampling protocol is not yet implemented or trained in v143.

## Verification

308412raw records are independently regrouped and their source targets checked through the model's batch-label path.11964saved-weight query predictions and true-label probabilities replay exactly using independently reconstructed suffix features, first/last original batch of every model/cohort/context cell. Full-context old-validation/reused-source head accuracies also match archived v140/v142training reports exactly. All raw archive hashes, model hashes and input source membership pass. This is research verification, not musicality or ordinary-Mac500ms certification.
