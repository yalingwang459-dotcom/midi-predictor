# v305 TRAIN replay features; v306 matched mixture: rejected

2026-11-26 Asia/Shanghai. Original workspace recovered after execution-server interruption. All four completed heads and optimizer files survived, as did the completed training report. Verification and backup completed after recovery; no retraining was needed to replace lost results.

## TRAIN-only source boundary

Old vocal replay uses exactly the 4,774 v286 TRAIN positions from 50 whole-work/collection groups. Old development positions/groups and the entire Rieding work stay outside TRAIN. Build observed-only fixed-piano IPVT features for requested histories 1/2/3/4/8/16, capped by available past. Rebase first observed onset only; retain subsequent source delta times and labels. No future target pitch/time/velocity in features, no segment joining or invented notes. Full-history repeat classes are descriptive and may be hidden in short views; they do not select draws or weight losses.

28,644 old TRAIN views, independently verified source labels/metadata and group/row exclusion. 48 distributed actual native-prefix feature checks cover all requested lengths. Input source hashes, row IDs and group boundaries pinned; all previous personal-research, reused development, ensemble-role and unknown pretraining/alias/rights limits remain.

## Matched experiment

Two arms(new-only/old-replay), seeds17/29, fixed200updates, batch48, AdamWlr1e-4/defaultweightdecay,clip1,evalmode, original pretrained parent. Only pitch projection changes; context features/backbone/other heads frozen. 800 actual new optimizer updates; these controls do NOT replicate v304 because the batch schedules changed.

Every batch first24new Torinesi positions AND requested lengths match across arms. Remaining24positions: independent extra-Torinesi permutation for control, old vocal TRAIN permutation for replay. Both slots have exactly4queries per requested length per batch. Independent seeded row and length streams are fixed before outcomes. Each arm total9,600queries; replay intentionally has half as many new-source draws, so this is an old-replay versus extra-new allocation comparison, NOT equal-new-exposure proof of a pure forgetting mechanism. No KL/auxiliary loss, target-class sampling, inference gate/cap/reroll or pitch repair.

Shared new4,800draws cover all4,541positions at least once. Control extra-new4,800also covers all4,541; treatment old4,800covers all4,774. New-only positions therefore have at least2visits versus replay newpositions at least1. Old development and Rieding are never sampled. All optimizer and five independent stream states retained.

## Fixed evaluation and results

Same primary80 and supplementary30 native IPVTcases asv304, now both suites frozen BEFORE v306updates. Report separate suite counts rather than treating30short streams as independent works. All110trajectories per checkpoint complete24notes. Parent primarySame8=2/AB8=3,shortSame8=0/AB8=1.

New-only primarySame8=2/2,AB8=2/2;shortSame8=1/1,AB8=2/1. Replay primarySame8=1/1,AB8=0/4;shortSame8=1/1,AB8=0/0. Both replay heads still loop at F4same3/stream17 AND introduce C4-C4short/stream17 Same8 absent in parent. Seed17removes AB8in this finite suite, but seed29has4primaryAB8versusparent3. Reject promotion; no favorable-seed selection or claim of solved musicity.

Old vocal source counts (same1240rows/view), parent1note287,2note270,long16=409. New-only1note151/159,2note209/243,long380/378; replay1note224/208,2note305/309,long396/398. Replay partly reduces old-source regressions and improves2note accuracy, but1note and long totals remain below parent. Long16genuine continuations46/63parent→38/43replay; exact exits8/62→6/5; background355/1115→352/350. These retention/exit failures independently reject both replay heads.

Rieding source counts parent1note28/527,2note70/527,long182/527; replay71/55,97/96,173/172. Short top1 gains do not establish general musicity; long accuracy regresses, development contains only one3sameexit and no genuine3samecontinuation. Reused source evaluation and unknown Lakh exposure prevent a final-test claim. Every evaluation length is conditioned on observed history only, but exact source nextpitch is still not an aesthetic score.

## Verification and recovery backup

All800updates bit-exactly replayed, resulting head weights, source metrics, optimizer buffers and all row/length sampler resume states checked. Paired common-new targets and context schedules match. All10,560trainednativepairs/flags structurally checked;192selected replay pairs independently regenerated (short1note, C4-C4two-note, F4three-note, Rieding16note). Verification replay is not another800experimentalupdates.

This time four heads AND four optimizer/sampler files are additionally backed up in `research-archives/replay-mixture-v306/research-checkpoints.tar.gz`, with per-file and whole-archive SHA256manifest and archive roundtrip verification. This supersedes creation-time report statements that these four checkpoint files were external-only. It does NOT mean all historical models, original pretrained parent or feature caches are Git-backed. Parent download/hash/config are pinned in v282; exact feature caches remain external and are needed for bit-exact training replay. The archive is a personal-research recovery artifact, not a Studio update or model acceptance/commercial license claim.

No Studio/backend/installer changes. Replay helps some retention measures but does not solve loops or all retention; this finite trial does not show all replay/context learning fails. Keep the original parent and all failed results for comparison. Further work should target contextual/relative melodic learning under broad source retention, not blindly repeat this unchanged small-head experiment.
