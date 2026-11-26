# v312–v314: separate history length, initial clock and cache behavior

2026-11-26. **Diagnosis only: zero optimizer updates. Studio unchanged.** This continues research after the failed v310/v311 objectives rather than repeating those training commands. The current Studio research backend is ObservedProgress/VisibleCurrent, not the Notochord parent/adaptations studied here; these research weights have not been promoted to Studio.

## Why audit before more training

The adaptation curriculum resets the history for each source query, keeps at most16completed notes, and rebases the first retained onset delta to0. Native continuous rollouts preserve the entire recurrent state across24new generated notes. Some native input fixtures also retain a nonzero initial onset delta. These are different conditioning contracts, not automatically a software error or proof of why loops occur.

The fixed study uses the original parent, v309retention17/29 and v311phase17/29. It replays their own frozen accepted histories without generating alternative answers. All550old trajectories are scanned for the first occurrence of Same4/Same8/alternating8. Forty selected streams (8per model, including known F4/C4 failures and Rieding controls) provide960fixed prediction steps for numerical comparisons. This is previously inspected material, not independent musicality or cross-style validation.

## v312 precondition failure preserved

The initial check expected a last16/rebased history to match continuous native cache whenever the total history had16or fewer notes. That expectation failed for parent Riedingmovement1 stream17 at step0:16input notes, but the first onset delta is12seconds. The original full cache preserves12; training-style rebasing uses0. Maximum logit difference0.2070155 is far above numerical tolerance. The original script/protocol and failure record are retained; this was not resolved by relaxing tolerances or discarding a seed. No optimization or new sampling occurred in this failed precheck.

## v313 controlled frozen-history comparison

Keep four paths separate: native continuous/full replay with original initial delta; packed full-history with that delta; packed full-history with initial delta0; and packed last16complete-note history with its first delta0. Thus initial-clock and truncation effects are separately measured. Native full replay also independently checks zero-start packed queries at steps0/16/23. Precision tolerance is2e-5, unchanged from v312.

Results: full-cache vs packed full raw maximum logit error1.669e-5; native zero-start replay vs packed zero-start maximum1.669e-5; reset/full native replay error is recorded separately. Within16notes, full-zero and window-zero inputs produce exactly matching logits in the selected queries. Across the110input streams,22have nonzero initial deltas. For the500selected prediction steps beyond16notes, truncation alone changes the top1pitch in75; mean total variation is0.08352. Different probabilities do not establish better music.

All four recorded Same8 failures across the five frozen models finish only after the available history exceeds16notes. However28of68Same4 trajectories and3of7alternating8 trajectories finish with16or fewer history notes. Their first completion chronology counts generated notes only, consistent with the historical flags; initial observed repeats are not reclassified as newly generated failures. The long-loop timing is an observational clue, not proof of truncation as the cause. Shorter failures already rule out treating a16note limit as a complete solution.

An independent verifier rescans all550trajectories with a separate sliding-window implementation and reexecutes135single-history native probability contexts (raw/zero/window for3cases×3positions×5models). Parameter values remain unchanged. None of these queries samples a new note or makes an optimizer update.

## v314 intervention design and negative controls

Compare three input-history policies with the same frozen weights, native IPVT sampler, all128pitches, maxpoly1, actual seeds and24new notes per stream. All arms normalize the initial onset delta to0: continuous full history, reset/replay full history before each onset, and reset/replay last16complete notes before each onset. Off-event sampling occurs normally after its on event, with no reset between them.

The reset/full negative control must reproduce continuous/full pairs exactly. For input fixtures already starting at0, continuous/full must reproduce the frozen historical baseline exactly. The16note arm must match the full arm until the visible history first exceeds16. This separates effects of replay/reset and initial clock from actual history truncation. No pitch ban, duplicate cap, reroll, penalty or output repair is applied; truncation is an explicit model-input intervention, not a weight-training improvement.

Models are parent, v309retention17 (control without recorded Same8), and v311phase29 (known failures);8previously inspected streams each. All3policies×3models×8streams×24pairs produce1728new note pairs with zero optimizer updates. This narrow retrospective diagnostic cannot qualify a new decoder for Studio or establish musicality. Do not present changed flags as training progress.

## v314 results and verified controls

| Fixed model (8streams each) | Full history Same4 / Same8 / alternating8 | Reset full history | Last16history |
|---|---|---|---|
| Parent | 4 / 1 / 0 | 4 / 1 / 0 | 3 / 1 / 0 |
| v309retention17 | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 |
| v311phase29 | 4 / 2 / 0 | 4 / 2 / 0 | 3 / 0 / 0 |

All576negative-control full-reset pairs exactly match continuous/full generation. All432applicable historical zero-clock baseline pairs match. All276pre-truncation pairs match across full/window. Thus the input-history intervention affects some late outcomes, not an RNG/reset-cache error. Window16removes the two selected phase29Same8 failures but leaves the parent F4Same8 failure, and shorter repeated patterns remain. This does not qualify windowing as a musicality solution or deployment fix. No latency benchmark or human listening acceptance was run.

Independent verification checks every1728pair structurally and recomputes all flags/control equalities. It also regenerates432pairs (three modes×two fixed cases×three models×24), exactly. Other1296main pairs are not independently regenerated. These432verification samples are not extra candidate training or additional independent musical tests. No new weights require archiving; scripts, protocols, traces and verification reports preserve this study.

## Pattern onset is not threshold completion

A follow-up derived chronology explicitly distinguishes when a run starts from when its eighth equal note completes. Of the four historical Same8failures, **three runs already start with16or fewer history notes**; allfourinput fixtures have initial delta0. Therefore the apparent coincidence of eight-note completion after16must not be interpreted as showing that excessive history initiated all loops. The independent start/end report preserves both numbers. The initial12second offset cannot explain those four historical failures either.

The findings support a narrow conclusion: native reset/cache implementation is consistent, training/evaluation initial-clock and history contracts differ, and context truncation changes some later rollouts. They do not identify a universal loop cause or resolve the missing learned repeat exits. The earlier source-fit failures remain valid evidence: the relevant training examples themselves were poorly predicted.

## Next research boundary

Do not retrain v310/v311 unchanged and do not ship a hidden history reset as if weights had learned better music. Before a subsequent model trial, specify a single explicit training/input clock contract and evaluate both long continuous feedback and any declared bounded-history policy against newly matched parent controls. Historical raw-clock/full-state reports remain frozen; a normalized/windowed candidate must not be compared to them as a weights-only improvement. Further investigation should address the next-NoteOn task representation and the supervision needed for specific repeat exits; these are hypotheses, not conclusions or already executed training. Studio remains unchanged, and the overall musicality goal is still unmet.
