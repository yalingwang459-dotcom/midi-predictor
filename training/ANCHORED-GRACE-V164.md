# v164: anchored written grace representation

Research-only codec in `anchored_grace_notation.py`; existing codec, trained models, production and installed Studio remain unchanged.

A main note advances the ordinary cursor by its written duration. A negative-offset grace event may occur at that cursor or strictly inside the most recent main note's written interval. It does not advance the cursor. This accommodates the actual Op.50 afterGrace anchor without moving it, shortening the main note, inventing silence or deleting ornaments. Source offsets and every marker remain in raw audit data; tokens contain role, pitch and written duration only. A grace token does not claim the event is before/after a future note; such interpretation is not inferred. Chords, overlapping ordinary notes, unanchored grace events and incomplete zero-origin contexts remain rejected.

Crucially, ties are not resolved into longer visible durations using future noteheads. All original written heads and tie markers remain intact. Consequently this is a written-event representation, NOT a next-performed-attack training dataset. No generated-history targets, END labels or phrase labels are introduced. No new source admitted or model optimized.

Actual source verification: Op.50 passes with937music events,867written noteheads,20graces,15retained tie markers, main end412quarters. All937prefixes are physically truncated in exported event data and re-encoded; visible tokens match exactly. This tests event-codec future independence, not a new compiler-source truncation experiment. Full compiler MIDI equivalence remains the separate v162/v163 evidence. Raw events match the original export exactly. All15Op.40contexts remain rejected (simultaneous music or late-start/gapped source Voices); none are silently repaired into standalone melodies.

Four new unit tests cover interior grace anchors, future mutation/removal, unchanged tied written heads, and rejection of chords/gaps/ordinary overlaps/unanchored grace. Full unittest suite:592tests pass. Evidence: `reports/anchored-grace-v164.json` and `research-archives/anchored-grace-v164/`.

Next gate: a causal tie/attack contract with source execution witnesses, followed by source/split clearance. Music quality and inference latency have not been retested or improved by this data-codec work.
