# Broader CC0 score acquisition and explicit failed training admission

2026-11-21. No model loads, inference, vocabulary fitting or optimizer updates. No training corpus expansion achieved yet; no Studio update.

## Frozen source roster

Acquire16complete first-selected movements from16OpenScore/StringQuartets work paths, pinned revision9be3df2ace482130fe031b9e8a647cdf112ed243and repository CC0-1.0license bytes. Same stable work-path hash ordering as earlier openscore.py; first12work groups are TRAINcandidates, next4reserved. The12TRAINcandidate paths span8composer names. All movements, staves, editions and transpositions of each work stay in its one group. No replacement of failed scores or reassignment of reserved material. Path grouping does not prove edition-family exhaustiveness.

This library and possibly these exact works were used by legacy models. They are NOTnewly blind sources. Quartet parts are ensemble lines, not human-annotated unaccompanied solo melody or aesthetic gold. Existing protected groups/Arban/Loeillet status unchanged.

## v233 converter failure is not bad music

Old score_to_midi uses960PPQrounding and source-repeat navigation. Preserve original compressed MusicXML, license, metadata, converted MIDI where produced, and per-score/part failures. It produces zero eligible candidates under whole-part no-grace/no-chord/no-overlap/nonzero-meter-event restrictions. Other failures include repeat navigation, ties, conflicting source marks and MusicXML parser errors.

An assertion comparing skipped grace count AFTER repeat expansion against grace count BEFORE expansion is invalid for repeated ornaments. It contributed failures and is not musical-quality evidence. That experimental script/report is retained as failed extraction, never used to train. Do not silently rerun old failure as a success or delete notes to pass it.

## v234 aborted preprocessing

An independent exact-quarter prototype using full music21stream repeat expansion and stripTies incurred excessive graphical-object copying/CPU/memory work. It was interrupted before final candidate dataset output. Status JSON and interruption log are archived. No model updates occurred. This is a preprocessing performance failure, not a model outcome.

## v235 bounded source-measure reader

Keep the same16work roster and split. Parse MusicXML semantic source parts, use a note-free source-measure repeat skeleton, preserve original no-navigation order, merge only contiguous same-voice/pitch source ties with rational quarters, and retain performed measure map/pickup padding. No full musical-stream copying and no MIDI PPQrounding. Actual meter value changes, source grace/chords, unresolved ties, overlaps and <64successors exclude complete parts. The field source_time_signatures records carried source meter state per performed measure; literal annotations remain in the original MXL. It is not a list of newly authored meter changes.

Float note rectangles use end-minus-start and known actual meter; runtime short-window prepare_historyparity is checked. This is notation-derived MIDI-like input, NOTproof the complete MusicXML/MIDIcan be imported by Studio. Fixed velocity80is an input default, not source expressive performance supervision; current next-event model ignores velocity.

Final outcome:

|Split|Eligible lines|Works|Next-note targets|
|---|---:|---:|---:|
|TRAINcandidate|0|0|0|
|reserved candidate|3|1|1629|

All eligible lines belong to reserved source score7070781. No use to repair the zero TRAINresult. Most excluded TRAINparts contain source grace notes; others contain chords, meter changes or unsupported navigation. This is a limitation of the current whole-part data contract, NOTlack of musicality in the repertoire. It does not justify more optimization on the old five works or a claimed larger training pool.

## Verification/recovery and next requirement

Independent label arithmetic checks every1629true successor against retained rational source events; all16original MXLbytes match the committed source archive. Re-read all eligible source parts and compare exact events, repeat maps, pickup padding and meter states. This repeats the source reader, not an independent MusicXMLinterpreter; max verified rational denominator8. Work split and transposition-invariant whole-line cross-split checks pass for these candidates. Tests cover no-repeat ordering, exact thirds/rest timing, contiguous ties, and rejection rather than deletion of chords/overlaps.

Committed v233archive recovers all16scores and conversion evidence. v235candidate archive and reports preserve the three reserved lines; v234status/log preserves the interrupted attempt. No training admission, blind/generalization, music-quality or minimum-Mac latency approval.

The useful next data change is explicit unsupported-event boundaries: preserve complete original works, train only real contiguous supported spans, and never join the notes on either side of omitted grace/chord/navigation events into a fabricated next-note target. Such a span schema needs a NEWfrozen protocol and fidelity tests; it is not retroactively applied here to obtain better admission counts. Reserved work groups remain reserved under any subsequent schema.
