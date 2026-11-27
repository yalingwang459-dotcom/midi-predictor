# v369: fixed versus periodically refreshed trajectory negatives

2026-11-27. Research only. No Studio/backend selector or installer update. Model architecture and raw next-note decoding remain unchanged: all128 pitches, learned duration and wait, no cap, reroll, repair, retrieval or forced pitch substitution.

## Prospective controlled question

v367 reduced long loops on its own77 TRAIN queries but retained the ordinary exact-prefix C4 failure. The v368 audit found every remaining preference-arm TRAIN loop had moved to a pitch trajectory different from its mined negative. v369 tests whether collecting current-model negatives during learning changes closed-loop behavior better than retaining the same old pool. It does not assume stale negatives are the sole cause.

Both seeds start from their complete v367 preference-arm weights. The fixed and refresh arms have the same existing model, source positives, draw lists and objective: original main complete-note1, extra/current/future losses.25, real positive24-note pitch CE.1 and own-frozen-parent-relative24-note pitch preference.5. Both arms get400 updates with a single persistent AdamW optimizer; it is not restarted at collection boundaries. Two arms×two seeds×400=1,600 new candidate updates. The protocol was frozen before training, with no early model selection or budget changes based on metrics.

Both arms generate raw greedy24-note continuations for all77 existing source queries immediately before updates1 and201 (steps0 and200). Refresh replaces a query's stored negative only if that actual output contains16 same notes or16 alternating notes. Otherwise it retains the previously stored negative. Fixed collects identical numbers of current queries but keeps the original v366 negatives. No bad trajectory is invented, and no alternative next-pitch label is fabricated for a negative context.

The reference model always stays at that seed's frozen v367 parent, even after the actor changes. It rescored adopted negatives with four CPU threads; all initial references also use four threads explicitly. Collection uses one thread and optimizer updates four. No thread state depends on whether a previous candidate was skipped on resume. Rollout query counts and training tokens match; additional reference rescoring and actual negative contexts vary, so wall-clock work and numerical kernels are not assumed identical.

The source positives/prefixes are exactly the verified shared77 from v366:67 source positions in the existing five TRAIN groups, with whole-melody transposition and uniform timing augmentation. They remain weak corpus/pattern-based preferences rather than human musicality ratings. The original shared admission passed eight queries/group and four same16/two-group coverage. That describes the admitted original bank; the dynamically replaced bank can have a different same16/AB16 balance. Per-round bank counts are recorded by the verifier, rather than silently claiming those negative-type counts remain constant. Positive repetitions and source targets remain unchanged.

No additional pieces are acquired and no original DEV, Rieding, Arban or ordinary C4 regression prompt enters training. Repeatedly reused DEV/primer suites are regression checks, not a new blind test. Existing source/edition credits and personal-research restrictions remain, with no commercial clearance claim.

## Causal trajectory learning and acceptance

Every trajectory query sees only prior notes: the last16 complete notes plus the actual full observed branch's repetition progress. Negative generated timing is legitimate past context; trajectory supervision scores pitch only, avoiding augmented timing-vocabulary targets. Ordinary full-note timing losses remain active. The actual future source target never enters its own prediction input. Trajectory forwards use evaluation mode with gradients, while ordinary supervised forwards use training dropout, identically in both arms.

The gate retains old/new source prediction and NLL, genuine repetition retention, TRAIN exit>=70%/continuation>=90%, F5 same8=0, no ordinary new same24, no new same24 in all55 exact-prefix64 continuations and no exact64 AB8 regression against the parent. Matched controls must also be considered before attributing an effect to refresh. Any such local pass would still require listening, blind cross-style tests, minimum-Mac latency checks and licensing review before release.

The objective is a sequence probability preference, not a hard grammar. A large preference margin can coexist with greedy cycles, and two collection boundaries do not guarantee broad coverage or a cure. No continuous background scheduler is implied by this bounded experiment.

## v370: generic repeat-prefix coverage audit

A separate read-only audit enumerates all17,877 source positions with verified24 real futures and all77 trajectory queries. It selects no regression pitch or primer and creates no labels. Source contexts whose last two pitches match include299 actual exits and78 actual continuations. The continuation positions all come from the Kopprasch collection, a further diversity limitation; the source exit counts are CPE6, Cavallini12, Kopprasch208, Quantz12 and Sitt61.

The77 chosen trajectory prefixes contain only six repeat exits and zero repeat continuations. Only one has input length2 with a repeated suffix; the others are one at length16 and four at length8. This concerns the beginnings of trajectory queries: it does **not** mean there are no repeated notes inside positive paths or no genuine-repeat supervision in the ordinary72+18+5 losses. v366 positives contain46 adjacent repetitions, and ordinary rehearsal still contains repeat/exit examples.

The v370 independent verifier recounts all17,877 source positions and77 shared queries using separate predicates. These measurements identify limited query coverage, not a causal proof that it alone explains every loop. An evidence-grounded next data intervention must cover actual repeat exits and legitimate continuations, including genuinely short observed histories, while retaining source identity/split safeguards. Adding more penalties on this same77-query set cannot be assumed to address that gap. No additional source has been admitted to training by this audit, and no additional optimizer update is counted.

## Results: refresh alone does not qualify

| Seed / arm | Adopted at0/200 | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Exact exit /62 | Exact64 max new same | Exact64 same24 cases | Exact64 AB8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|17 fixed|[0, 0]|286|150|11|8|64|2|16|
|17 refresh|[7, 0]|289|153|12|9|64|2|10|
|29 fixed|[0, 0]|315|148|20|7|64|1|3|
|29 refresh|[5, 6]|316|151|20|8|64|1|7|

Every model still adds64 C4 notes after the exact two-C4 prefix (0.375seconds each, no gaps, velocity80). All four candidates fail frozen source/native gates. Refresh has small source-count improvements over fixed in both seeds but not sufficient retention; AB8 improves in seed17 and worsens in seed29. A zero-adoption second round in refresh17 means all77 queries no longer exhibit the specified16-note patterns at update200; it does not say final ordinary inputs are musical or loop-free. Refresh29 produces six eligible new negative paths at200 despite five replacements at0.

The independently verified per-round bank counts are the authority on changing negative-type coverage. Successful adoption, source fitting or learned trajectory margins cannot stand in for all55 exact-prefix64 checks. This bounded two-refresh design does not solve the C4 failure. It does not prove every online-negative method is ineffective; the v370 context audit motivates a separate source-coverage intervention instead of assuming additional refreshes alone provide missing query contexts.

## Independent replay and preservation

All1,600 candidate updates are independently replayed in a separate process, including every loss/token/RNG trace, exact final weights and optimizer states for all four initial/final/optimizer archives. Every optimizer state reaches step400 without a restart. Both arms' preupdate0 rollouts exactly match within a seed. The own-seed frozen reference weights remain unchanged and every source positive/prefix remains unchanged.

All14,784 collection note-on/off pairs are regenerated exactly during replay;864 adopted causal path contexts are independently checked against their preceding notes. The admitted negative bank has9 same16/68 AB16 paths initially. Refresh17 has8/69 after each collection; refresh29 has9/68 at0 and6/71 at200. These changing type counts are recorded rather than assumed equal to the initial bank.

The verifier independently checks113,088 raw curve queries (max NLL delta2.76e-7) and2,640 scalar repeat decisions. It checks17,568 ordinary/F5 note pairs and regenerates1,056 selected pairs exactly; it checks14,080 exact64 pairs and regenerates768 selected pairs exactly. Other final paths are checked structurally and against saved aggregates, not all regenerated again. Every frozen failure and matched comparison is rebuilt. Reproducibility confirms execution, not musical quality.

The source-coverage follow-up is documented in [REAL-REPEAT-COVERAGE-V371-V372.md](REAL-REPEAT-COVERAGE-V371-V372.md). No candidate from this trial is selected for Studio, and no listening, blind cross-style, minimum-Mac latency or commercial acceptance is claimed.
