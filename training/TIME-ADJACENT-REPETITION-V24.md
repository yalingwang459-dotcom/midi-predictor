# Correct time adjacency in repetition controls — 2026-10-25

Fix inference-time counting, not music training or a release. No installer/app update.
Previously the recovery trigger, optional hard guard, optional soft repeat penalty,
and displayed pitch-only horizontal statistics could count equal pitches across a
rest. That does not mean temporally consecutive repeated notes.

## Revised semantics

A run requires separate events on the same track, identical pitch, and each onset
matching the previous note's end. A rest of even one24th-quarter tick resets it;
overlap or a track/pitch change also breaks it. One long note counts once, regardless
of duration. Floating comparison tolerance is1e-6in caller time units to absorb
arithmetic roundoff, not a musical rest threshold. Inference uses24tick units.

Also check the model's proposed NEXTonset: if it follows a rest or overlaps, do not
apply the continuous-run penalty, guard, or probability-recovery trigger. Use predicted
timing, never the actual future target. Learned pitch probabilities are not changed
by this fix. Source note times/durations are not rounded or rewritten to remove rests.

`note_repetition.py` centralizes touching events, contiguous groups, aligned event
checks and tail-run counting. Lightweight and legacy inference provide complete
observed events plus predicted next onset. Evidence reports observed vs effective
run lengths and whether temporal adjacency was checked. Horizontal heuristic input
is limited to the current connected phrase; the UI's reported stats use timed blocks.

The old pitch-list-only helper signature is retained solely as explicit untimed
compatibility for historical research callers; actual inference paths now pass timed
events. `horizontal_stats(pitches)` remains the historical pitch-sequence statistic;
`horizontal_stats(pitches,events=...)` is time-aware and marks this in its result.
Old research reports/data and v22trained feature definitions are NOTquietly changed
or relabeled as time-aware. Future retraining must use corrected feature/data versions
rather than claim the old weights learned the new semantics.

The experimental sampling switch at3and old opt-out hard cap4are still PROGRAM
settings, not trained composition rules or newly validated thresholds. This fix only
corrects what 'continuous' means; it does not endorse those settings or justify release.
No candidate is installed on the user's computer.

## Verification

214Python tests pass, including new cases for touching notes, one-tick rests,
one-tick overlaps, partial runs after a rest, long held notes, pitch/track changes,
upcoming predicted rest, alignment errors, timed statistics and real small-model
backend evidence. Real legacy weights were also exercised on four separated F5notes:
no penalty/guard is triggered and displayed longest contiguous run is1.

Re-run full known-case192trajectory diagnosis with the corrected counting and predicted
next-onset check, plus the same frozen source next-note/feedback tests. Records:
`reports/f5-contiguous-repetition-v24.json` (compact summary; full report SHA256/local
ignored archive included). The original F5failure has touching notes, so fixing gaps
must not be presented as curing that learned failure. The decoder remains experimental,
with no hard guarantee against long repeats or musicality certification.

Reproduce the full diagnostic:
`python scripts/diagnose-f5-decoding.py --output training/runs/f5-contiguous-repetition-v24-full.json`
No new installer is generated. Packaging file lists include the helper only for a
future authorized build; the previously created archive is not rebuilt or resent.
