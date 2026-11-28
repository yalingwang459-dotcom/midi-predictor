# Genuine longer histories, v382–v383

This is a research comparison of a 16-note and a 64-note observed input window, not a Studio release. The prior [v379–v381 study](CONTEXT-COVERAGE-V379-V381.md) found exact recurring model inputs after deterministic greedy output; adding training crops alone did not remove the short loops. A repeated exact input under the same stateless decoder has the same output. That observation motivates testing more history; it does not prove that more history cures poor music.

## Sources and causal inputs

v382 restores actual preceding events for the same 2,478 existing TRAIN repeat-prefix positions (377 instrumental supplement, 2,101 admitted notation-voice positions). It preserves their previous last-16 input and actual next-note target. Original instrumental line events are reconstructed from the contiguous source target ledger; notation voice histories come from the original admitted segment and score-time evidence. There is no stitching across excluded rests, ties or segment boundaries and no target/future event supplied as an input. All 64,597 preceding events were independently checked. Only 644 positions have more than 16 preceding notes, and 249 have at least 64; maximum 476. This is limited long-history coverage within already used source lines/segments, not a new independent long-form instrumental corpus or full-piece performance traversal. Personal research source permissions do not establish commercial clearance.

## Frozen comparison

Both seeds initialize from the corresponding v380 dense parent. Control sees up to 16 authentic preceding notes and long sees up to 64. Both have exactly 1,372,192 parameters with identical initial state dictionaries and raw factorized pitch/duration/wait decoder. The same existing 16 learned position embeddings are reused: the most recent 16 positions retain indices 0–15, older indices wrap. Those indices are not claimed to be musical beat positions. Padding is ignored by packed recurrent execution. No hard repetition cap, pitch substitution, retry, probability masking or retrieved source continuation is used.

Both branches use the same 200 main/extra/future/pair batches and the same 32 direct source-position/target slots per step. Each receives the same full-observed-history single-pitch progress feature. Source histories and targets, model parameter count and random streams match; valid sequence lengths and token work intentionally differ. Existing 16-note rehearsal, real-future auxiliary and trajectory preference losses remain. Direct next-target pitch CE has coefficient 1 in both arms. Four 200-step runs total 800 new optimizer updates; this is a fixed pilot budget, not a claim of compute equivalence to previous 400-step studies.

Preflight checks original and new short-input hidden states exactly equal, unchanged pitch argmax on 2,916 queries per seed, and 72 selected original greedy notes per seed exactly equal. CPU-one-thread preflight on this server includes feature construction and next-note heads: 64-note-window P95 is 6.85/6.80 ms across 100 timed calls per seed. It excludes application/network overhead and is not a minimum-Mac benchmark or a latency guarantee.

## Acceptance and verification

The fixed v367 source/retention benchmark and old unambiguous TRAIN exit70%/continuation90% thresholds remain. All 55 original timed greedy primers are checked at 64 and **128** generated notes. Same8 and AB8 must both be zero, and exact input cycles within the 128-note suite also reject a candidate. Extending the horizon prevents presenting a failure merely postponed beyond 64 as a cure. A finite pass would still not guarantee arbitrary-length music. Some longer repeated phrases can be musical: exact-state recurrence counts do not by themselves measure perceived quality, and are reported separately from short same-note/alternating failures.

The independent checker reconstructs source features, matched target schedules and frozen-parent preference references; replays every optimizer update in another process; compares all losses, token/RNG traces, final weights and optimizer state; checks original source scores and raw curves; recounts generated event flags; and exactly regenerates selected ordinary, F5, 64-note and 128-note cases. Other archived generated pairs receive event/metric checks, not independent neural regeneration. Previously used DEV and primer sets are regressions, not fresh blind tests. Listening and minimum-Mac checks remain outstanding. Initial/final weights, optimizer state, protocol and draws are archived together with source and verification receipts.

No Studio/backend/installer changes are made by this study.

## Fixed-budget results

| Seed | Window | TRAIN exit /271 | TRAIN continue /66 | Old DEV /1240 | Rieding /527 | Genuine repeats /63 | Max same (128) | Same8 cases | AB8 cases | Exact input cycles /55 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 16 | 209 | 65 | 309 | 153 | 19 | 6 | 0 | 2 | 55 |
| 17 | 64 | 208 | 65 | 308 | 153 | 19 | 6 | 0 | 2 | 18 |
| 29 | 16 | 221 | 65 | 334 | 140 | 22 | 15 | 5 | 3 | 55 |
| 29 | 64 | 214 | 65 | 340 | 142 | 22 | 14 | 5 | 2 | 51 |

All four fail the frozen acceptance gates. 64-note histories reduce exact-input recurrence counts within 128 steps but leave genuine short-pattern failures, and do not establish a stable cross-seed musicality improvement. The long seed29 candidate has 14 consecutive equal pitches and five Same8 cases; selecting only seed17 would hide this regression. Some source accuracy improvements coexist with worse NLL and retained DEV failures. TRAIN exit/continuation fit clears its thresholds in all four, so that narrow source-fit result does not imply successful closed-loop generation. The longer context pilot is not a cure and is not installed.

## Completion and read-only influence audit (v384)

All 800 optimizer updates were independently replayed exactly, including losses, token/RNG traces, final parameters and optimizer states. Four initial/final/optimizer archives are verified. The checker independently rebuilt 4,956 source contexts and checked 24,184 final source-fit queries, 113088 raw curve queries and 2640 scalar repeat decisions. It checked 17568 ordinary/F5 event pairs and regenerated 1056; checked 14080 exact64 event pairs and regenerated 768; checked 28160 exact128 event pairs and regenerated 1536. Remaining pairs were not independently neurally regenerated. The producer reports preserve their original replay-pending flag; the separate completed verification receipt supersedes that historical status.

v384 runs 19824 read-only source queries with fixed final weights, identical actual next targets and identical full observed-repeat progress. On each model, it compares actual last16 and last64 inputs; 644 positions have additional past notes, while 1,834 short histories match in pitch argmax (small packed-batch floating point differences, if present, are recorded). This measures sensitivity to genuine older input, not new training, fresh evaluation or musical quality.

| Seed | Fitted arm | Changed argmax /644 | Correct with16 | Correct with64 | NLL with16 | NLL with64 |
|---|---|---:|---:|---:|---:|---:|
| 17 | control | 12 | 536 | 536 | 0.68938 | 0.696112 |
| 17 | long | 8 | 535 | 534 | 0.693081 | 0.69124 |
| 29 | control | 43 | 542 | 515 | 0.637353 | 0.91149 |
| 29 | long | 21 | 538 | 533 | 0.659122 | 0.649924 |

The next investigation should distinguish weak effective memory from insufficient authentic long-history supervision before enlarging the window again. Neither lower recurrence counts nor TRAIN source fit is an installation criterion. Persisting same-note, two-note and retention failures remain explicit blockers; finite regression tests do not certify music.
