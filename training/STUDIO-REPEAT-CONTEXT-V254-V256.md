# Repeat-context ambiguity and visible-run cue, 2026-11-24

Research only. Both tested seeds fail; no Studio/installer replacement, model promotion or scheduled background training. Same-note and music requirements remain unresolved.

## v254: what can these actual inputs distinguish?

Use all62v251Kopprasch repeated-note contexts (28actual exits,34actual continuations), all four fixed v252models, and genuine suffix lengths1/2/3/4/8/16/32/64. Hash the actual float32 embedded input matrix after current-duration masking and visible-duration insertion. Work identity and target are absent. Rounded6hashes are a sensitivity diagnostic only; model inputs/notes are never rounded. Each source continuation remains unchanged. Actual pitch and repeat/change labels are grouped separately.

| Visible suffix | Distinct actual inputs | Empirical pitch fit ceiling | Empirical repeat/change ceiling |
|---|---:|---:|---:|
|1–4notes|6|35/62|55/62|
|8notes|38|54/62|60/62|
|16notes|50|61/62|61/62|
|32notes|56|61/62|61/62|
|64notes|62|62/62|62/62|

These are **unweighted within-pool majority counts on overlapping TRAINrecords from two technical studies**, not population bounds, recommended labels, aesthetic correctness or a reason to memorize source phrases. More history can distinguish more of these recorded cases, but that does not establish appropriate unseen continuation.64is beyond the training suffix roster and is diagnostic only, not an instruction to solve music by extending context.

At16notes, actual pitch modes of the two v252balanced models match35/62 and25/62source successors, versus an empirical61/62majority fit ceiling. This identifies finite source-fit headroom, not a proven unique cause of loops. A visible consecutive equal-pitch count is deterministically recoverable from existing observations; it **does not split any exact input group**. It cannot resolve cases with identical visible input. A cue therefore adds no information and is tested only as an optimization aid. Prior v215input aliasing, v204contour features and progress/attention experiments remain relevant failed comparisons, not erased history.

All496context rows, exact/rounded groups, labels and1984full-history model probability queries independently reproduced. Max batched/full probability error3.31e-7; actual modes retained. No source targets were changed, no model trained in this audit.

## v255: controlled visible-run cue trial

Both seeds start from their v252balanced final weights. Both arms zero the previously unused RNNinput column35 in the parent; parent inputs were always0there, so this preserves initial outputs exactly. Same parameter shapes, all other parent values, data/pools, true targets, new common RNGstreams255000/255500/255900+seed, populated horn replay, fresh AdamW0.001clip1, batch60,256updates perrun. Total1024new optimizer updates. Every source draw and count is shared within a seed.

Zero-cue always inputs0. Run-cue inputs log(visible consecutive equal-pitch attacks)/log33 in column35. It uses only the actual supplied suffix, resets at its start or pitch/role change, and grows beyond32without clipping. It never reads earlier hidden source notes, source IDs, future targets/endings, or imposes a repetition cap/change. Incremental cache maintains this same causal count and matches full rebuilding. Zero-cue column norm stays0; learned run-cue column norms are0.356737(seed17) and0.351121(seed29), so this is not an inactive-cue test.

This is a narrower member of the previously tested contour/progress-feature family, not an entirely new architectural approach. It is deliberately small; no minimum Mac latency or production cache certification is claimed.

| Legacy greedy12prefixes perseed | Zero17 | Cue17 | Zero29 | Cue29 |
|---|---:|---:|---:|---:|
|Complete24|12|12|12|12|
|Generated Same8/AB8|0/0|0/0|0/0|0/0|
|Direction12|5|5|3|3|

The original source/development/complete-sketch gates remain unchanged and both candidates fail. Technical `same8=0` on12prefixes is not proof of solved repetition or music. Protocol wording inherited “uniform final”; the actual named control is `zero_cue`, and **both arms use the same balanced replay**, as the frozen arms/design/sampler specify. It is not a comparison of uniform versus balanced sampling. No data, model selection or threshold was changed to hide that wording issue.

## v256: targeted source and user-relevant F5 results

Freeze all four v255final models, same62source contexts, and F5prefix lengths1/4/12with24rawgreedy outputs. No new selection rule, correction, best-seed choice or fabricated F5gold target.

| Actual source successor fidelity | Zero17 | Cue17 | Zero29 | Cue29 |
|---|---:|---:|---:|---:|
|Exit: exact pitch /28|1|1|0|0|
|Exit: wrongly stays same /28|15|15|28|28|
|Continue: exact pitch /34|30|30|34|34|

The cue changes probabilities but does not improve these source pitch decisions. Source continuation is only one composed answer; the binary tendency to remain same when the score changes is separately reported.

The original prefix12/24F5case no longer occurs in either cue or zero control after these extra updates. It cannot be credited to the cue or called stable recovery: cue29 with prefix4 produces13further F5notes before changing (17visible repeats including input), while its zero control produces6before changing. Cue17/zero17both add4F5notes after prefix4and prefix12. Other seeds/prefixes differ. These are retained failures, not a universal musical rule banning Nrepeats. The F5test uses relative-input research models, not instrumentation of the installed app.

Both source metrics and self-feedback therefore reject this cue as a fix. Current samples already include actual continued and ended repeats; adding data or a deterministic count alone is insufficient in these finite trials. Do not conclude that all available contextual information has been learned, nor that the remaining issue can be repaired by a fixed turn, universal cap or an untested sampling policy.

## Verification and retained state

v255 verifier checks source pools and complete sampler reconstruction, RNGstates and per-stratum counts, optimizer256steps perrun, parent/final hashes, active cue weights, and reproduces all source/development and48legacy sketches.498repetition exposures total across four runs are shared within each pair. Model/optimizer/RNG finals and both parents are in the recoverable tar. This verifies the programmed sampler and states/counts, not a bit-for-bit replay of every optimizer update.

v256 verifier rebuilds all248source queries and12F5trajectories/288decisions. All five chosen classes and generated events match exactly. The inherited probability1e-8check initially fails on cached/full float arithmetic; original failure log is retained. Max measured selected-probability difference is2.70e-7. Use the project's already established2e-5probability tolerance, while retaining exact class/event equality; no model, source, traces, generation policy or music threshold changed. This numerical verification is not a musical acceptance gate.

Fourteen focused model/replay/selection/runtime tests pass, including bit-exact parent initialization, cached versus full run counts with learned nonzero weights, same-pitch packed-batch boundaries, reset on pitch change, and no fixed run cap at40observations. No heldout model calls or listener acceptance; no production promotion.

Next work must review how genuine continued and exited contexts affect conditional learning and feedback, rather than repeat this feature, oversampling or blind extra epochs. Existing direction/mass/future/attention and joint-event studies must be checked before proposing a similar objective as a new cure. A context-pair analysis must not label another musically possible continuation as universally wrong, use hidden future state at inference or copy complete source phrases.
