# v311: supervise repeat-versus-exit probability mass during training

2026-11-26. This distinct follow-up was designed after v310's fixed-final failures and TRAIN fit audit. No Studio or decoder changes.

## Fixed comparison

Fresh original parent, same two seeds17/29,200updates each, exact v30948query TRAIN draw/length schedules, optimizers/LRs/clipping, old-one-note KL1 and auxiliary NLL0.1each. Pitch CE129 is unweighted, as in v309: v310's8x weighting is not used. Frozen v309 same-seed controls are reused, not retrained. v311 contributes400new updates, separate from v310's400. No continuation from selected v310 checkpoints and no coefficient sweep.

Add a coefficient1 training-only auxiliary classification loss when the observed prefix has at least3notes with its last3pitches identical. Take the existing native128 pitch logits: one binary logit is the previous pitch logit, the other is logsumexp of the other127pitches. Gold next pitch determines repeat(label0) or exit(label1). The auxiliary is0.5mean repeat CE plus0.5mean exit CE, with a missing class contributing zero in that minibatch; if neither class is present the loss/gradient are zero. This is class-balanced within present minibatch groups, not a claim of exact epoch-level balance. The original specific next-pitch CE still teaches which pitch to choose. Gold class is only a supervision target, not an input to prediction.

No added inference parameter, runtime branch, repeat ceiling, pitch ban, reroll or output repair. The temporary excluded previous-pitch logit is used only to calculate the aggregate OTHER-class training probability; all128real pitches remain available in unchanged native generation. The final pitch model architecture and parameter count are unchanged. Genuine continuations remain positive supervision.

Both seeds must preserve parent source correct/NLL1/2/16, long cohorts and Rieding source/auxiliary behavior; primary80/short30 Same8/alternating8 must not regress against parent and matched v309. Same4 is descriptive. Fixed final200, no checkpoint selection. Failure means no promotion, not a coefficient search. No claim of musicality, Mac <500ms certification, cross-style success or commercial clearance.

## Verification and limits

Preflight independently inspects all19200TRAIN queries: prefix/class membership146continues+162exits for seed17,137+151 for seed29. The binary aggregate logit loss and gradient agree with independent probability-domain BCE to1e-12; short histories have exactly zero phase loss/gradient. The parent one-note teacher checks remain unchanged. Preflight uses zero optimizer updates. A diagnostic tensor-to-scalar warning during a zero-gradient assertion is harmless; no model update or data handling is affected.

As in v310, save atomic model/optimizer states every50steps, independently replay final50per seed (100verification operations, first300main updates not reexecuted), recompute source scores and cohort/auxiliary NLL, check all native pairs structurally, and regenerate four fixed native trajectories per seed (192pairs). Full TRAIN fit audit separately evaluates all436TRAIN repeat-prefix positions using strictly past-only logits for parent, v309 controls and v311 candidates; zero further updates and no development gradients.

The same repeatedly inspected vocal/Rieding development remains in use, not a fresh final holdout. No new corpus or augmentation was introduced; finite instrumental and source/pretraining overlap limitations remain. Git final-weight archives contain only final GRU+pitch parameter deltas and SHA manifests, requiring the original pinned v282 parent for strict reconstruction. Optimizers, intermediate snapshots, parent and feature caches remain outside those archives; do not call this a complete workspace backup.

## Fixed-final result: rejected

| Model | Vocal correct1 / 2 / 16 (of1240each) | Rieding correct1 / 2 / 16 (of527each) | Primary80 Same8 / alternating8 | Short30 Same8 / alternating8 |
|---|---|---|---|---|
| Parent | 287 / 270 / 409 | 28 / 70 / 182 | 2 / 3 | 0 / 1 |
| v309 control17 | 265 / 318 / 421 | 35 / 93 / 186 | 0 / 0 | 0 / 0 |
| v309 control29 | 272 / 329 / 415 | 34 / 86 / 190 | 0 / 2 | 0 / 0 |
| v311 phase17 | 273 / 314 / 392 | 25 / 87 / 174 | 0 / 1 | 0 / 0 |
| v311 phase29 | 271 / 306 / 390 | 28 / 91 / 176 | 1 / 0 | 1 / 0 |

Old vocal length16 exits correct4/62 and3/62, wrong same45/62 and49/62; genuine continues43/63 and50/63 (parent46; controls49/57). Background345/1115 and337/1115 (parent355). Primary Same4=5/13, short Same4=3/4. Phase29 introduces short30 Same8 absent in parent and controls. Phase17 introduces alternating8 relative to its zero-failure v309 control. Neither candidate meets the fixed source/trajectory criteria. An exit prediction different from the single source target is not automatically unmusical; nevertheless exact-source and wrong-repeat failures plus native loops prevent a claim that the task is solved. No listening or Mac acceptance occurred; Studio unchanged.

Across v310 and v311, this session performs **800actual main optimizer updates**, not1600:400per distinct treatment, with frozen v309 controls reused. Independent final-quarter replays total200 additional verification operations after both verifiers completed; those operations do not count as new candidate training. Preflight and TRAIN fit audits make zero optimizer updates. No late coefficient search, favorable-seed selection or installer promotion.

## TRAIN fit audit (zero further updates)

All436TRAIN repeated-prefix targets are evaluated for both genuine continuation and exit, on the same past-only context16 basis as v310. This is not an unseen test or proof of musicality.

| Model | OldTRAIN exits correct/173 | NewTRAIN exits correct/55 | OldTRAIN continue correct/113 | NewTRAIN continue correct/95 |
|---|---|---|---|---|
| Parent | 16 | 4 | 84 | 78 |
| v309 control17 | 17 | 3 | 86 | 79 |
| v309 control29 | 13 | 4 | 98 | 83 |
| v311 phase17 | 20 | 2 | 92 | 85 |
| v311 phase29 | 15 | 4 | 99 | 86 |

Mean repeated-pitch probability on newTRAIN exits decreases from control0.491/0.509 to0.443/0.464, but wrong-same argmax counts rise from43/46 to47/47 of55. Lower aggregate repeated-pitch mass therefore does not establish a correct next pitch; the remaining mass can be spread across other pitches while the repeated pitch still wins. The diagnostic does not prove a universal cause of free-running loops, but directly shows that this auxiliary objective has not learned the required source exits even on TRAIN.

v310 and v311 both fail. Repeating these unchanged objectives or claiming that more optimizer steps alone will solve musicality is unsupported. The next research design should investigate the information and supervision needed to distinguish specific repeat exits and their next-pitch destinations, alongside closed-loop runtime/input alignment, before another prolonged training run. No runtime correction or universal ban on musical repeats is authorized by these results.

## Completed execution verification and backup

The100final-quarter replay operations match exactly in losses, final parameter deltas and optimizer buffers. Source/cohort/auxiliary metrics independently recompute. All5280generated pairs pass structural checks;192selected pairs regenerate exactly. The phase preflight independently repeats unchanged. Two final-weight archives pass extraction/hash checks. The first300main updates and remaining native trajectories were not independently regenerated. Both seeds fail the predefined acceptance checks; no promotion. Across the two experiments:800new main operations,200verification replays, zero further updates in preflight/TRAIN fit audits.
