# v205 source-first repertoire audit, 2026-11-20

This stage collects and verifies candidate material; it performs zero optimizer updates and loads no model weights. It does not establish improved musicality or update Studio.

## New material and split

Source: MutopiaProject at revision2144afd6f52d56c5b6995b8b589ef1268b3139f0, fetched through the supported Git transport after the GitHub API endpoint returned403. The roster and collection-level split were frozen before compilation or model-output inspection.

- Hans Sitt Op32 Book1: all20complete compiler score outputs preserved, with original files and Erasmo Fernandes attribution. Edition declares Creative Commons Attribution-ShareAlike2.5, not Public Domain. Ten complete outputs pass strict monophonic/fixed-meter observation checks:3,998actual successor positions. Ten contain overlapping sounding notes and are excluded whole; no highest-note extraction, chord deletion or cropping. All SittOp32movements/editions belong to one TRAIN-candidate group. Compiler filename IDs do not certify source etude numbering or20independent work families.
- Jean-Baptiste Arban, Method for the Cornet: First Studies, Michael Firbank edition declared Public Domain. All50complete outputs pass the same checks:4,833successors. The entire source collection is reserved and never admitted to TRAIN. There are45distinct whole-line interval/rhythm/rest fingerprints;50outputs are not50independent test compositions. These are technical brass exercises, not aesthetic gold or a substitute for independent listener review.

This adds candidates from two composers to the source archive, not evidence that the model has learned either composer. Share-alike source editions retain attribution and license links; no claim is made that resulting commercial model weights have been legally cleared. No noncommercial-only data is substituted or silently called Public Domain.

## Fidelity and overlap verification

The installed2.25.12converter generated invalid tempo syntax for the Sitt source. Failed conversion/source/logs are retained. The existing stable2.24.3converter/compiler successfully processes both sources. Explicit source repeats are unfolded at verified score roots; original source files remain unchanged. Baseline MIDI and an empty read-only Voice engraver smoke compilation match every MIDI message, delta, track and resolution in70outputs. This smoke test is not a source-symbol observer or independent proof of ornament semantics.

All8,831eligible successor labels are independently verified against original compiler MIDI ticks, including next pitch, interval, duration, onset delta and silence. Observations use the same native-style floating rectangles and shared Studio history encoder; sampled suffixes match the runtime service preparation. Complete archive/source/converted/witness hashes are retained. No note quantization, inferred voice selection or nonzero meter-event deletion is used.

Candidate TRAIN and reserved groups are disjoint from each other and existing protected groups. Against the current v196MIDI TRAIN/development pool there are zero exact transposition-invariant whole-line cross-split duplicates and zero matched16transition interval+rhythm/rest windows across TRAIN/reserved boundaries. The16transition screen is descriptive, not a legal or aesthetic threshold or proof of all possible aliases. Older archival corpora and protected score-only sets have not been exhaustively checked; no perpetual untouched/blind-test claim is made.

`training_ready=false` is intentional for this candidate-stage report. Any later admission must be explicit, retain collection grouping and TRAIN-only timing vocabulary construction, and keep Arban reserved. Existing Grieg development has been reused historically and must not be described as fresh evaluation. Source suitability, standalone musicality and eventual cross-style coverage remain unverified.

## Preservation

`research-archives/studio-repertoire-v205/candidates.json.gz` contains the candidate observations/labels. `source-and-compiler-evidence.tar.gz` preserves all original/converted scores, licenses/attribution in headers, compiler logs including the failed version attempt, MIDI witnesses and the frozen protocol. Preparation and independent-verification scripts plus candidate/protocol/verification reports reproduce this stage. Completed preparation guards report zero new sources/updates rather than silently overwriting the audit.
