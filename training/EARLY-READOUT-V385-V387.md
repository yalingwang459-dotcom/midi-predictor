# Earlier-state readout: v385–v387

Research only; no Studio or installer update. This follows the rejected [v382–v384 genuine longer-history pilot](HISTORY-WINDOW-V382-V383.md). More available input is not evidence that the model uses it well, and neither a parameter update nor passing a source-fit metric proves musicality.

## Diagnostic and hypothesis

v385 reconstructs the exact current hidden states and differentiates the actual source-target log probability with respect to each historical input representation, for all 249 admitted TRAIN anchors with at least 64 preceding events. Reconstruction error is zero. Median ratio of mean gradient norm at lags 33–64 to lags 1–8 is 0.000157/0.000995 for seeds 17/29;243/221 of 249 positions are below 1%. This is a **local sensitivity diagnostic**, conditional on these used TRAIN contexts and this representation. It is not absolute input importance, proof of the sole cause of loops, or a music evaluation. Older notes can affect recurrent states even when a local gradient is small.

The hypothesis is that reading earlier recurrent outputs directly may make earlier information more accessible than routing everything through the final state. The model still sees at most 64 real events; this is not indefinite persistent memory. It cannot create missing past information in a two-note prompt.

## Matched architecture and preflight

Both arms add a zero-initialized 256×256 projection (65,536 parameters). The **control** projects the final recurrent state. The **memory** arm projects the mean of top-layer recurrent states older than the most recent 16 input events. These states and their ordering-dependent representations arise entirely from actual observed past events. When no earlier state exists, both project the same final state. Both compute the same packed recurrent sequence and earlier-state pool, so parameter count, inputs, tokens, random streams and forward pooling are matched. The projection input and its gradient route differ; exact wall time or backward-operation equality is not claimed. No motif counter, repetition cap, rejected-note retry, pitch substitution, source retrieval or probability mask is added.

Both arms have 1,437,728 parameters versus 1,372,192 in their parents. Both initialize from the corresponding v383 long parent with the added projection zero. Before training, all 2,478 source hidden states are bit-identical to the parent, and selected native outputs are unchanged. A nonzero test matrix independently verifies the mean-readout implementation, including short-history fallback and variable padding. Preflight CPU 1 server next-note P 95 ranges approximately 7.8–11.3 ms, including feature construction and factorized note heads. This is not a minimum-Mac or application/network latency benchmark.

## Frozen data, training and rejection criteria

Each seed has 400 updates per arm: 1,600 new optimizer updates in total. The same main rehearsal, short extra targets, real-future auxiliary, old trajectory preferences, direct actual next-note anchors, losses and optimizer settings are retained. Each direct batch has 32 positions; both arms use the same actual 64-history source bank and same full-observed single-pitch progress. No source labels, splits or target notes are changed. Sources remain 2,478 existing TRAIN anchors with 64,597 independently checked past events;644 positions exceed 16 notes and 249 have at least 64. Histories stop at original admitted line/notation-segment boundaries. No new independent corpus or commercial clearance is claimed.

Acceptance remains pinned to v367 rather than the regressed initialization parents. All source, ordinary native, F5, source-fit and 64-note regression gates remain; all 55 timed greedy 128-note primers must have zero Same8/AB8 cases and zero exact input cycles within the test horizon. Meaningful legitimate repetition remains allowed. Exact-state recurrence is reported separately because a longer repeated musical phrase is not automatically an unpleasant two-note loop. A finite test pass would not guarantee indefinite loop-free generation, musicality or cross-style performance. DEV and primers have been used before, so this is not a fresh blind evaluation.

Independent verification reconstructs source features and matched draws, checks provenance hashes, exactly replays every optimizer update in another process, compares final weights/optimizer/RNG/losses, independently checks raw curves and source decisions, verifies the readout formula with loops instead of a vectorized mask, recounts all archived event metrics and exactly regenerates selected native/64/128 cases. The separate completed receipt, when present, supersedes the producer reports' historical replay-pending flags without rewriting frozen producer records.

v387 is a read-only, same-final-weight switch between the two readout inputs on all source anchors plus three known 128-note primers. It checks that predictions cannot diverge before genuinely earlier history is available. Switching a fitted model's mode is a counterfactual sensitivity probe, **not another trained matched arm**, and its source accuracy is not a new held-out music score.

The v387 audit also independently reconstructs target-gradient flow for all 249 available 64-note TRAIN contexts under each fitted model's actual readout mode. This tests the proposed pathway, not whether its greater or smaller sensitivity improves music.

## Completed fixed-budget results

| Seed | Arm | TRAIN exit /271 | TRAIN continue /66 | Old DEV /1240 | Rieding /527 | Genuine repeats /63 | Max same (128) | Same8 cases | AB8 cases | Exact input cycles /55 | Readout norm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | parent | 208 | 65 | 308 | 153 | 19 | 6 | 0 | 2 | 18 | — |
| 17 | control | 253 | 66 | 283 | 152 | 17 | 5 | 0 | 39 | 50 | 0.519341 |
| 17 | memory | 247 | 66 | 287 | 151 | 17 | 7 | 0 | 18 | 20 | 0.439272 |
| 29 | parent | 214 | 65 | 340 | 142 | 22 | 14 | 5 | 2 | 51 | — |
| 29 | control | 251 | 66 | 337 | 142 | 21 | 13 | 3 | 34 | 47 | 0.513717 |
| 29 | memory | 245 | 66 | 332 | 142 | 22 | 14 | 3 | 49 | 47 | 0.430809 |

Parent rows are already trained v383 long models before any v386 update, not untrained models. Control/memory comparisons use the matched 400-update budget; parent comparisons are retention checks and do not isolate a causal mechanism. All four new models fail the frozen acceptance criteria. A smaller failure count relative to a degraded control is not a repair, and no candidate is installed.

All 1,600 optimizer updates were independently replayed exactly, including losses, token/RNG traces, weights and optimizer states. Both arms have identical token and random traces within each seed. Four initial/final/optimizer archives verified. Source contexts checked: 4956; independent source-fit queries: 24184; raw curve queries: 113088; scalar decisions: 2640. Ordinary/F5 pairs checked/regenerated: 17568/1056; exact 64: 14080/768; exact 128: 28160/1536. Remaining generated pairs receive format/metric checks, not independent neural regeneration.

## Same-weight readout effect and gradient probe

The read-only v387 audit compares both readout inputs under the same final weights: 19,824 source queries plus 3,072 raw generated pairs across three known 128-note primers. The 1,834 short-history source logits are bit-identical between modes. Counterfactual readout choice is not another fitted control and does not qualify music.

| Seed | Fitted arm | Changed argmax /644 | Correct: final-state | Correct: earlier-state | Actual-mode median old/recent gradient ratio |
|---|---|---:|---:|---:|---:|
| 17 | control | 19 | 597 | 595 | 0.00023264 |
| 17 | memory | 16 | 586 | 594 | 0.00953922 |
| 29 | control | 13 | 599 | 598 | 0.00077821 |
| 29 | memory | 14 | 594 | 595 | 0.01071529 |

These diagnostics distinguish a functioning learned path from a no-op, but do not establish improved musicality. Direct earlier-state access has not passed the actual closed-loop/source gates. Further investigation should address trajectory learning and source/target representativeness instead of assuming another wider window or stronger memory path will cure repetition. Preserve legitimate repetitions and retain fresh held-out/listening/minimum-Mac validation as release requirements. No Studio/backend/installer or commercial acceptance is granted.

The earlier-input pathway is measurably active: fitted-memory old/recent gradient ratios are approximately 0.00954/0.01072 versus control 0.000233/0.000778. This did not deliver better closed-loop music. The follow-up [v388 full instrumental-history bank](INSTRUMENTAL-HISTORY-V388.md) is independently prepared, with no model updates yet, to address ordinary-melody context coverage rather than adding another memory head.
