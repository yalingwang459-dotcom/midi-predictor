# v377–v378: diversify supplemental repeat targets without deleting repetition

2026-11-28. Research only. No Studio/backend selector or installer update. The model architecture and raw next-note decoder are unchanged. The64-step probes simulate repeatedly accepting one-note suggestions; they do not add a multi-note output API. No cap, forced transition, source lookup, reroll or pitch replacement is introduced.

## Conservative source admission

The v376 provenance audit found72 of78 continuation positions in the377-position supplement came from Kopprasch study40. Those are valid notation targets, not proof of a parser defect. This study tests a broader supplemental source distribution while retaining those original targets and holding the amount of continuation/exit supervision fixed.

The existing v274 source audit had checked327 MusicXML bodies and found148 eligible, explicitly identified monophonic lyric-bearing voice parts, with independent music21 pitch/onset/duration checks. Ties, rests and graces split segments; navigation and incomplete/unsupported measures are quarantined. v377 reuses the pinned event/evidence archives and selects only **exact collection groups already present in the current old TRAIN split**. No alias expansion or new/reserved/DEV group admission is made. The source-candidate directories remain untouched.

From81 eligible score files in40 existing TRAIN groups, v377 retains all2,101 positions with at least two identical final observed pitches and an actual next note:1,334 actual exits and767 continuations. It includes qualifying short segments rather than requiring24 future notes. Each row has a single real target and authentic2/4/8/16 input views. The raw source note durations and score-derived gaps are retained, with explicitly declared notation velocity80. This is vocal-source material for melody learning, not independent instrumental/performance gold or newly acquired independent works. Existing OpenScore CC0 edition declarations are retained; underlying composition and prior-weight commercial clearance are not asserted.

Coverage requirements were frozen before counting: at least five source groups per target kind and at least two per kind/history-length cell. Continuation support spans38/35/30/18 groups at lengths2/4/8/16; exit support spans40/40/39/30. All cells pass. The independent v377 verifier reconstructs score-global times using complete measure widths, compares every source prefix and target against the producer's local-gap calculation, verifies all2,101 selected positions, checks the source-evidence archive hash and proves exact TRAIN-only selection. No segments are stitched together.

## Matched controlled training

Both seeds start from their v375 anchor-arm weights. Both arms use the same existing model, main72+extra18+five-current/future objectives, old77 trajectory positive/preference objectives and direct pitch CE coefficient1 on32 supplemental anchors. Each arm receives400 updates with a persistent optimizer: two seeds×two arms×400=1,600 candidate updates. Budgets, sources, sampling and gates are frozen before updates.

The frozen trainer retains an inherited first-line docstring mentioning an earlier zero-loss control. That docstring is stale: the executed v378 formula and pinned protocol use direct CE coefficient1 in both arms, as independently replayed. The source file is preserved exactly as run.

Control continues drawing the old1,458 views through complete shuffled epochs. Diverse retains the exact same16 even-numbered slots and replaces the16 odd-numbered slots with actual voice-source examples. **Every replaced slot matches its original target kind and observed history length.** Therefore total continuation/exit counts, input lengths, tokens, primary draws and dropout RNG match across arms. The target itself remains a true source note, not an arbitrary different pitch. Future labels are used for offline sampling strata and losses, not passed into model input.

New collection groups cycle uniformly within each(kind,length) cell, with shuffled row queues within each group. This changes source role, work emphasis and note/timing content intentionally; it is not an isolation of one scalar source weight or a claim that all newly eligible views are consumed. The original study40 targets are not deleted or relabeled. The old377 source positions remain represented in both arms.

Acceptance retains the **fixed v367 source/native benchmark**, rather than gradually weakening standards by comparing only to already regressed v375 weights. The prior unambiguous L16 TRAIN exit>=70%/continuation>=90% checks remain. Strict same8=0 and AB8=0 checks on the55-primer64-step greedy suite are added prospectively. Source retention, F5, sampled behavior and all prior long-same gates remain required. None is an inference rule. Known regression inputs, including C4, have source overlaps and are not a fresh blind test. Music/listening, broader instrumental evaluation, minimum-Mac latency and licensing checks would still be needed after any local pass.

## Results: a source-distribution effect, not a loop cure

| Seed / arm | Old TRAIN exact exit | TRAIN continuation | Old DEV /1240 | Rieding /527 | DEV genuine /63 | Exact64 max same | Exact64 same8 | Exact64 AB8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|17 control|206/271|65/66|287|147|11|6|0|8|
|17 diverse|184/271|63/66|307|154|16|6|0|10|
|29 control|215/271|65/66|299|147|16|9|1|4|
|29 diverse|198/271|65/66|324|144|18|9|3|1|

The old-source fit tradeoff is explicit: controls have twice the old-supplement slots, and reach206/271 and215/271 exact exits; diverse reaches184/271 and198/271. Diverse improves old DEV pitch counts by20/25 and genuine repetition by5/2 versus control. Rieding improves in seed17 but declines in seed29, so this is not consistent cross-style improvement. All old continuation cohorts remain high. These are repeatedly used regression/source metrics, not a fresh blind evaluation or proof of musicality.

Both arms have the same maximum same-note runs,6/9. AB8 rises8→10 in seed17 and falls4→1 in seed29. Thus source diversification does **not** establish a stable loop improvement relative to its matched control. Both diverse models still fail the declared native/retention gates; seed17 also misses the70% old-source exit gate. No candidate qualifies for release. The measurable concentration was a representativeness problem, not a proven sole cause of loops. More source balance alone must not be described as a complete solution to autoregressive behavior.

## Verified exposure and independent replay

Each arm receives12,800 extra anchors. Seed17 has2,613 actual continuations and10,187 exits in **both** arms; seed29 has2,602/10,198 in both. Control study40 continuation counts2,411/2,403 fall to1,196/1,193 in diverse: source shares92.27%/92.35% become45.77%/45.85% within this supplemental continuation branch. This is not the study's share of the entire training corpus or total gradient. Both arms still expose all377 original positions. Diverse samples1,525/1,524 of the2,101 added positions and all40 source groups; it does not claim every new position/view has been learned. New work counts differ by at most one inside each(kind,length) cell.

All1,600 candidate updates are independently replayed in a separate process with every loss/token/RNG trace, final weights and persistent optimizer state exact. Four complete initial/final/optimizer archives are retained. All6,046 source-anchor contexts and target identities are checked independently; all24,184 final source-fit queries are checked using different97-query batching and scalar loss calculations. The verifier independently rebuilds paired draws and proves the half-slot replacement and kind/length matching. It pins the unchanged v367 acceptance benchmark as well as the v375 initialization parents.

It independently checks113,088 raw curve queries (max NLL delta3.26e-7) and2,640 scalar repeat decisions. It checks17,568 ordinary/F5 pairs and regenerates1,056 selected pairs exactly, plus14,080 exact64 pairs with768 selected exact regenerations. Other final paths are structurally checked and against saved summaries rather than all regenerated again. Every declared failure and matched comparison is rebuilt. All four candidates remain rejected.

The next research step needs a prospective question about why autoregressive behavior remains unstable after real source fit improves; source balancing alone is not an established cure. History information, source musical role and sequence behavior must be evaluated without introducing inference-time correction or claiming that target memorization supplies musicality. No listening, fresh blind cross-style, minimum-Mac latency or commercial acceptance is claimed. Studio remains unchanged.
