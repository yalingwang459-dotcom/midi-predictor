# Continuous supported MusicXML spans, preserving unsupported-event boundaries

2026-11-21. Source preparation and research-only admission; no model inference, vocabulary fitting, optimization or Studio update.

The previous whole-part contract rejected every TRAINcandidate because common classical notation contains grace notes, chords, ties or changing meter. This new protocol keeps the ORIGINAL16work roster, first12TRAIN/next4reserved split, and source bytes. It changes the extraction contract explicitly to maximal supported spans; it is not a model improvement or a retroactive reclassification of v235.

## Preserve source, never join across an omitted event

Record each original named part's note/grace/chord/tie events with source attack indices, measure index, rational onset/duration and boundary markers. Original MusicXML remains in v233archive; raw trace is a boundary/identity representation, not a replacement for all symbolic chord/tie details. Unsupported attacks, connected overlap components, repeat/ending boundaries, actual meter changes and ambiguous measures split spans. Source ties are ALLexcluded as boundary events here, not partially interpreted or merged into invented targets. Rests remain represented by exact note-onset gaps. Notation-order spans never cross navigation marks or pretend to have expanded a repeat.

Retain maximal spans>=17notes (>=16real successors), not pieces chosen by model score. Every pair must have BOTH consecutive original attack IDs and consecutive raw event positions. It cannot jump over grace/chord/tie/boundary rows. Each span gets known source bar phase at its first note and an explicitly translated time origin; all source relative timings remain exact. Span boundaries are unsupported-input cuts, NOTcadences, phrase endings or training ENDlabels. Shorter supported spans are recorded but excluded by the frozen minimum, not silently attached to another span.

Default velocity80is an input placeholder, not expressive supervision. Quartet-part segments remain ensemble lines, NOTunaccompanied solo aesthetic gold. Exact source-quarter data are turned into MIDI-like rectangles; short-window backend parity is verified, not complete native MIDI import.

## Frozen data outcome

|Split|Supported spans|Eligible works|Next-note targets|
|---|---:|---:|---:|
|TRAINcandidate|1312|12|73017|
|reserved candidate|118|3|5116|

All FOURdesignated reserved work groups remain reserved, including one MusicXMLparser failure with zero eligible spans. No reserve-to-TRAINswap. Earlier legacy models used the OpenScore library and may have used these works; no newly blind claim. Existing protected/Arban/Loeillet groups remain unchanged.

50transposition-invariant equivalent whole-span clusters occur, ALLwithin the same work. No cross-work or cross-split whole-span cluster. These are authored repetitions/doublings and correlated examples, not50independent sources, plagiarism claims or automatically bad labels. Do not infer unique-note count from target73017. Short common motif overlap and alternate editions still need conservative interpretation.

## Fidelity evidence

An independent verification script reopens original MXLfrom source bytes and checks107831original attack identities, source measure offsets/durations and eligible note types against the raw traces. It checks all78133target pitches and exact rational duration/onset/rest labels, consecutive source indices/raw positions, and79563individual source bar-phase matches. All pass. Runtime window encoder parity checks pass during extraction. Source/archive/reader hashes frozen and checked. This uses the same music21parser, not an independently implemented MusicXMLinterpreter or human listening review.

Tests cover grace boundaries without deleting successors, chord/tie boundaries without stitching, repeat boundaries, whole connected overlap exclusion and meter changes preserving following supported material. No copyrighted audio or user uploaded tracks used.

## Admission, not model success

The separate admission JSON now permits ONLYthe12TRAINgroups in a fixed research comparison; earlier candidate/report training_admitted=false values are pre-admission snapshots. Reserved groups must not be optimized, used for timing-vocabulary fitting or silently renamed new blind data. No model training has started from this data in this phase.

Next comparison must hold model/initialization/decoder/budget constant and use TRAIN-only timing vocabulary shared by arms. Balance work exposure and report source/retention/raw multi-accept metrics for both seeds, with unchanged failure gates. Use old training-only control, not favorably selected seeds. Do not equate a larger corpus with coherent melody, and do not keep tuning on reused evaluation material. Independent listening and the user's low-end Mac latency requirements remain prerequisites to a Studio update.

Candidates, complete raw-event traces, reports and admission decision are committed; v233archive provides original16scores and CC0license. No trained checkpoint or installer is claimed.
