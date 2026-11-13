# v149: explicit source-voice link contract

Completed2026-11-13. Data/schema work only:0optimizer updates,0predictor queries,0admitted training rows, no installed Studio or model changes. This defines which factual source events could supervise one-note prediction, rather than inventing a highest-note melody from the v148polyphonic candidate.

## Actual per-voice source evidence

All8original BWV1002violin movements are compiled again with a read-only per-movement notation observer. Every observedMIDIequals its immutable v148baseline. Every exported context is kept separate by movement and source stream; explicit source Voice IDsA/Bare identity, **not verified lead/accompaniment roles**. No voice is selected by pitch height.20source contexts are retained,12containing notes and8timing-only contexts.

The written export contains4010note events, grouped into3816notated same-voice onset groups. This is distinct from v148's4001playedMIDIattacks: written tie continuations are not new played attacks. The contract preserves all original source events and leaves tie regions unsupported rather than relabeling continuations as new notes. Zero-time layout anchors remain separately preserved with the rawTSV, not treated as musical rests.

| Primary source-link status | Count | Meaning |
|---|---:|---|
|unique_source_voice_link|3568|Adjacent groups each contain one supported pitch; current-to-next clock relation is nonoverlapping and no flagged tie/grace/meter issue|
|ambiguous_next_multi_pitch|70|Next source group has multiple note members; no unique pitch target|
|unsupported_current_multi_pitch|136|Current source group does not provide a scalar note anchor|
|unsupported_tie_region|24|Written ties/possible continuations require resolution before ordinary note supervision|
|unsupported_meter_transition|6|Reported context meter changes; clock semantics remain to verify|
|no_further_observed_source_group|12|End of a recorded source voice; censored, not an inferred phrase ENDlabel|

These are primary mutually exclusive statuses; overlapping concerns remain in the raw group facts.3568is a count of structural source links, **not3568validated melody training examples**. Full past context, melodic role and performed order are not yet certified.

## Implemented contract

`training/source_voice_contract.py`retains every raw event and all simultaneous members. It records the immediately next source group, without skipping a chord to find a convenient later singleton. Only supported singleton pairs expose a candidate next pitch and exact rational gap. All other pitch/gap labels remainNone, not zero, not a repeated-pitch label and not the model's UNKNOWNclass. MIDI0is a valid pitch. Genuine source repeats remain valid.

Grace timing, unmatched tie markers, possible tied continuations, note overlaps, unsupported pitches and reported meter changes are explicitly unsupported. No rounding, duration cropping, voice switching, chord-tone choice or phrase-end fabrication is applied. Ordinary slurs/printed Doubleheadings are not promoted to cadence/phrase labels. Source links refer exclusively to their own real source histories; no generated history receives a borrowed source future.

The6reported meter transitions are not automatically claims that Bachchanged meter there. They remain raw exporter facts pending source/global Timingalignment review; no later event is used to silently rewrite an earlier clock. Likewise, a voice ending can precede the end of another simultaneous voice and cannot be called a composition ending.

## Verification

All TSVevents are independently parsed into their original contexts, and every group member, immediate adjacency, nullable target, exact gap and status is checked by a separate implementation that never calls source_voice_contract. Eight baseline/observer MIDIcomparisons pass. New regression tests cover chord ambiguity, current-group ambiguity, preserved rests, legal same-pitch repeats, validMIDI0, exact rational gaps, overlap refusal, ties with intervening graces, unmatched ties, meter flags and final-voice censoring.

No source is inserted into current TRAIN. Candidate rows must first satisfy source repeat/traversal and written-clock/ornament verification, genuine full-context encoding and a declared target role. A factual unique next note in source VoiceBdoes not prove it is a good solo melody. The next integration must mask unsupported labels explicitly; None must never become a fallback note or END. Broader works and independent evaluation remain required. A data contract passing tests is not a musicality/latency pass or a new learned predictor.

Completed counts:3816group records comprise3804actual adjacent-group links plus12censored final groups, not3816known future notes. All4010written note events and every group/record were independently verified across20TSVcontexts;8observer/baseline MIDIpairs match.546unit tests pass. Current contract recomputes all20raw contexts exactly after conservative intervening-grace tie handling was hardened; no actual candidate labels changed. These checks establish data/schema integrity, not musicality or ordinary-Maclatency.
