# Recover actual repeated-note support, then test it, 2026-11-24

Research only. Same-note and melodic-development goals are not solved. No Studio update, installer, model promotion or background scheduler.

## Correct the scope of the previous search

The current small old/solo training mixture lacks four-note-repeat transitions. That is **not** absence from all project archives: v105 Kopprasch horn material already contains them, was historically on the TRAIN side and was used in earlier experiments, including v106/v118. SOURCE-TRANSPOSITION-V118.md already reports continued/ended repetitions. The previous focus on finding new scores was too narrow. This recovery is not new repertoire, newly blind data or proof the repetition problem is caused by insufficient examples.

v251 recovers all34historically eligible solo horn studies from the existing pinned notation observer. Current ordinary-span contracts produce56spans/11304targets; original study identities and source event/attack indices are retained, with all studies one complete collection group. Unsupported boundaries are not stitched or skipped to create successors. Written full duration, rational actual onset/gap and concert pitch (hornF written minus7) are preserved; articulated performance durations are not substituted. Negative notated pickup phases initially fail the nonnegative MIDI observation contract. Rebasing by the equivalent positive phase modulo the bar fixes this with whole-bar translation only; every resulting phase is independently checked against original source phase modulo meter. No note/timing interval is changed or removed to make it fit.

Source records are the existing Jay Anderson CC-BY-SA3.0 edition, not Public Domain. Original62files and attribution are archived. Personal research admission only; no commercial/production weight clearance is claimed. Source-only independent verification reconstructs11304targets and112runtime parity cases. Counts:1271direction exits,1420direction continuations,28four-equal-note exits,34continuations. The62repeat targets are concentrated in studies40/43, not34independent sources or broad musical coverage. All existing protected groups stay excluded.

## v252 matched pilot

Both seeds start at v240 expanded parent weights. Uniform and balanced arms each receive256new updates (1024total), batch60, fresh AdamW0.001, clipping1, unchanged five-head loss and raw delta decoder. Old45samples/batch plus15new work-uniform samples among two solo works and ONE horn collection. All arms share a TRAIN-only timing vocabulary, with parent semantic rows preserved and extra rows initialized weight0/bias-8. Both initial and final retention are checked. No matched old-data-only extra-budget arm exists: parent gains must not be attributed solely to source expansion.

Uniform keeps all base positions. Balanced changes only eligible first-five new slots which selected the horn collection and have at least4observed notes. It rotates four real source strata: direction exit/continue and repetition exit/continue. Selection preserves the horn collection and selects one actual (span,index); all observed notes still come from that one span. No old/solo replay, fabricated source targets, hidden future inputs, concatenation, output cap, forced turn, retry or altered decoder. Same base RNG and constant separate replay draws across arms.

Actual additional repetition exposures: seed17 gets51exit/61continuation, seed29 gets57exit/77continuation,246total. This time repeated-note replay is actually populated, unlike v248. Fixed final256, both seeds retained.

| Legacy raw greedy12prefixes perseed | Uniform17 | Balanced17 | Uniform29 | Balanced29 |
|---|---:|---:|---:|---:|
| Complete24 |12|12|12|12|
| Same8 generated notes |0|0|0|0|
| AB8 |0|1|1|0|
| Direction12 |1|5|1|1|

Both candidates fail unchanged gates. Seed17 creates AB and more directional cases; seed29 fails duration accuracy retention despite resolving an AB case. No installer/Studio replacement. Parent and matched controls remain archived, not cherry-picked into an accepted result.

## v253 source fidelity and F5 checks

Freeze all four final models, all62actual source repeat positions (16visible notes maximum), and three half-beat F5(MIDI77) prefixes of lengths1/4/12, with24rawgreedy predictions each. No invented gold answer for F5, output correction or retry. These are research models, not instrumentation of the installed Studio.

| Source repeated-context fidelity | Uniform17 | Balanced17 | Uniform29 | Balanced29 |
|---|---:|---:|---:|---:|
| Actual next change: exact pitch, /28 |8|2|4|4|
| Actual next change: incorrectly stays same, /28 |0|19|0|7|
| Actual next repeat: exact pitch, /34 |0|33|0|21|

The additional samples teach legitimate continued repetitions, but do not reliably teach their exits. In the F5 prefix12 test, balanced seed17 emits24additional F5notes; uniform seed17 instead enters an AB loop. These are both failures, not evidence that the uniform model is musically qualified. Other seeds/prefixes differ; no best-case selection or universal threshold is justified.

The24F5same-note decisions have selected pitch probabilities ranging **0.177865–0.396905**. Each time F5 is the most likely individual pitch, while60–82%of total probability is spread across other pitches. Raw argmax repeatedly selects the individual mode. This is a measured mechanism in this failed variant, not proof that every historical loop has the same cause or that sampling alone solves music. v241/v244/v246 already show sampling tradeoffs in jumps, rhythm and clock conflicts. Do not recycle unqualified sampling as a newly discovered cure.

Legacy `same8` flags inspect generated pitches only. In balanced17's prefix4 probe, five further F5notes are produced before leaving F5: nine visible repeated notes when the supplied prefix is included, despite generated-only `same8=false`. The prefix12/24F5failure is36visible same notes. These failures remain in full event traces; a zero generated-only flag is not a user-visible repeat guarantee.

## Reproduction and next constraints

v252 verification independently reconstructs every source pool and supervised draw, span/collection identity, optimizer256steps perrun, generator states, parent/final checkpoint hashes, and all source/development/raw sketch scores. Final models, optimizer/RNG states and both parents are recoverable from tar. v253 independently rebuilds248source queries and all12F5trajectories/288decisions, including exact classes, probabilities and events. Existing span/replay/probability tests pass. No heldout model calls or new listener approval.

Stop treating addition/oversampling of legitimate repeats as a sufficient cure. Any next phrase/context or coupled-event experiment needs a matched control, explicit actual-source exit/continue fidelity, full user-visible repetition counts and retained timing/listening gates. Review prior contour/progress/attention/joint-event trials before calling a similar feature or sampling policy new. The current evidence does not warrant another identical training run, deployment, a universal repetition cap or labeling the user's synthetic F5prefix with an arbitrary source successor.
