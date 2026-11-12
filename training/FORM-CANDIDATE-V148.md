# v148: intact solo-score form candidate and polyphonic event preservation

Completed2026-11-12. Source-only candidate,0optimizer updates/0predictor queries/0new TRAINtargets. Installed Studio, source TRAINset and production model unchanged.

## Exact source and honest compatibility boundary

MutopiaProject/MutopiaProject revision2144afd6f52d56c5b6995b8b589ef1268b3139f0, `ftp/BachJS/BWV1002/partita-1/partita-1-lys/violin.ly`. J.S.BachPartitaIforSoloViolin, edition entered/maintained byErikSandberg, source Reproduction ofAutograph, Mutopia-2013/01/12-180. Original header explicitly declares PublicDomain/typesetter dedication; source attribution retained. This is not blanket downstream model clearance. All19original files are hash-preserved.

The original aggregate entry fails under installed LilyPond2.25.12because its filename strings use unsupported `+`concatenation. Official convert-ly did not resolve it. The failed compile, script, protocol and log are preserved in `research-archives/form-candidate-v148-stopped-includes`. We do not claim the unmodified aggregator compiles.

A narrow reviewed adapter changes only8filename assignments to their intended literal violin include paths, in a SEPARATEcopy. Every other source file is byte-identical. A separate direct ordered include list and the observation-only entry produce exactly the same8MIDIfiles as the adapted aggregate(16comparison pairs). Each of the8original movement files also compiles independently without the broken aggregator and yields exactly equal MIDI. No note/chord/rest/articulation expression is edited.4adapter regression tests cover reversibility, music-body preservation and rejecting ambiguous declarations.

## Actual formal evidence and selection effect

Eight source score headings alternate four dances and fourDoublemovements. They support four ordered formal-relation candidates, ONEcanonical work. Cello/viola transpositions/other editions remain the same work group. This is not8independent pieces, new composer coverage, exact theme/variation pitch alignment, phrase boundaries or cadence annotation.

| Movement | Source title | Compiled note attacks | Current strict monophonic reader |
|---|---|---:|---|
|1|Allemanda|536|Rejects polyphony|
|2|Double|380|Accepts|
|3|Corrente|476|Rejects polyphony|
|4|Double|955|Accepts|
|5|Sarabande|268|Rejects polyphony|
|6|Double|299|Accepts|
|7|Tempo di Borea|533|Rejects polyphony|
|8|Double|554|Rejects polyphony|

Total4001compiled attacks. The existing eligibility rule would retain only movements2/4/6(1634attacks), allDoubles, while rejecting every original dance. Last simultaneous-onset groups in dances1/5/7contain4/3/3members. Even movement3has only1simultaneous group but is rejected whole. No chord component is removed to make it eligible.

This is a concrete representation/selection effect in ONEcandidate, not proof it explains all existing failures or thatDoublesare unmusical. It shows why silently selecting only parser-compatible passages can lose relevant source structure. The source is already solo violin even though it contains multiple simultaneous pitches: solo instrumentation is not synonymous with monophony.

## Working preservation interface, not a melody-target shortcut

`training/pitched_event_groups.py`now preserves all4001played note fields(onset,duration,pitch,onvelocity,channel), all simultaneous-onset membership and the complete merged MIDImessage stream. OriginalMIDIfiles retain track structure. Held notes remain held through later attacks; no highest-note/lowest-note selection, voice assignment, quantization, missing-off repair or new source note is introduced.5newtests cover chord-member durations, overlapping held notes, channels/velocities, exact clocks and rejecting ambiguous retriggers.

Compiled MIDIplayed durations are NOTwritten notation durations. The full original scores and observation traces remain alongside this played-event view; it is not mixed into the existing written-clock TRAINcodec. Simultaneous groups are not inferred chord roots, harmonies or independently verified melodic voices. No event is advertised as a unique next melody note.

Performance/unfolded repeat order is NOTyet verified; printed formal order and compiler-native repeat semantics only. Formal relation positions are not aligned at phrase/note level. Candidate therefore stays NOTTRAININGREADY. Nothing is trained on the three accepted movements merely to increase sample count. CurrentBachmaterial is already one TRAINcomposer; this single candidate is not cross-style expansion.

## Independent checks

19original hashes match pinned Gitobjects.8literal include edits independently reconstructed;18other source files unchanged.8original movement recompiles match. All4001note fields are independently reconstructed with per-track clocks, rather than the exporter's merged-track pairing; all onset memberships/monophonic decisions and all merged messages match.532existing+newunit tests pass. No neural model is loaded for these source checks; no prediction/musicality/Maclatency gain is claimed.

Next gate is explicit: preserve complete source structure while defining which genuine source event, if any, supervises the user's ONE-next-melody-note task. Require verified melodic-role or honest partial/unsupported-target semantics, exact written clocks/ties/ornaments and repeat order, whole-work isolation, broader composers and source-supported structure labels where available. Never choose a chord's top note and call it a verified melody, label a cropped passage as a phrase ending, or repeat old future-head/cadence-auxiliary experiments as an untested cure. Future architecture work must keep the user interface one-note and ordinary-Mac constraints; this data interface adds no runtime production compute.
