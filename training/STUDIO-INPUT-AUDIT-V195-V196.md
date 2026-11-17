# Studio task/input audit after user quality failure

2026-11-17. The user reports collapse after3/4written notes and unusable
accompaniment. This audit performs **zero optimizer updates**, changes no weight
pins, creates no installer, and makes no music-quality claim. The latestv192/
v194experimental weights were never installed. Criticism of the existing Studio
output remains valid; more training steps are not evidence of usability.

## Installed research model/append audit

Twelve fixed synthetic3/4note sketches,0.5beat rectangles,80BPM,24successive
acceptances,all six pinned research models. Each step goes through the actual
ResearchNoteEngine.generate/prepare_history path and is compared to independent
full-context rebuilding. This does not access the user's Mac process or prove
which menu model they selected. Old interval/SkyTNT modes are outside this audit.

72cases,70complete24,1690accepted-note steps. Zero incremental-versus-rebuilt
note/class mismatches; maximum logit difference below5e-6. Ten cases develop an
8note A/B cycle; two stop at invalid raw MIDI pitch. None of these fixed cases
reproduces four identical generated notes. Thus this audit reproduces short-
context cycling, **not the exact user's reported identical-note incident**.
It neither rules out all GUI/request-state bugs nor denies the user's report.
Periodic flags are diagnostics, not a universal prohibition on trills/repeats.

The shipped models remain raw five-head argmax with no reranking or repeat cap.
A shared-encoder refactor preserves all72case outputs and1690acceptance steps
exactly. Passing these equivalence checks is not musicality acceptance.

## Training observations differ from MIDI observations

Eleven source lines/7376attacks,excluding Op50 because its matching isolated MIDI
was not located. MIDI and causal-source attack pitch orders agree exactly.
5475positions differ in metrical phase,35in first/current duration,15in outgoing
tie metadata,20in completed duration,10in grace role,and20in onset spacing.
Counts overlap. The eleven lines include Grieg development, which is audited
but never admitted to training.

Differences reflect *representations*: score phase includes observed pickup/
layout resets, while Studio derives phase from absolute MIDI beats; written
first-tie duration and score grace tags are absent from the piano-roll contract.
This does not mean the notation is wrong, every mismatch is harmful, or the
entire musical failure is thereby explained. Prior source-query metrics did
not directly measure the user's cold, hand-written MIDI completion task.

## Shared observation contract and candidate only

`training/midi_observation.py` now defines the same observation function used by
`prepare_history` and candidate preparation. A written note rectangle supplies
its full known duration, ordinary note role, no invented tie symbol, and MIDI
clock phase. Short histories are contiguous observed suffixes; recurrent features
are recomputed on the suffix so its first incoming interval is unknown. Whole-
bar origin rebasing consults only observed notes, preserves pitch/duration/
velocity, and never guesses a pickup or quantizes notes.

The parallel v196 MIDI-task candidate has8TRAINcandidate lines/fiveworks,
6049next-note positions,plus119Griegdevelopment queries kept separate. This is
not more repertoire than v194: it is a different task encoding of existing
verified source witnesses. Playford02andPurcell are explicitly excluded because
existing Studio rejects their nonzero-tick meter events; complete originals are
preserved rather than silently stripped/cropped. Op50 is not assumed verified.
These exclusions and changes require review before any training admission.

Targets retain exact original MIDI tick pitch/duration/onset/silence. Observation
floats reproduce native start and end-minus-start arithmetic. No future score
symbols are inserted into observations.315actual prepare_history window checks
pass. Eight new tests cover legacy equality,shared server observation,future
independence,short-prefix incoming-interval reset,whole-bar rebasing,and invalid
note rejection;684total regression tests pass. `training_ready=false`, zero
optimizer updates, no source admission, no changed model probabilities. This
is infrastructure/task-alignment work, not an output cure.

## Accompaniment is a separate unresolved model/task

Recent research training updates only the tiny next-note GRU. The separate
SkyTNT accompaniment checkpoint has not been trained by those experiments.
Its constrained causal decoder injects melody events chronologically and
samples accompaniment before injecting later known melody attacks. Whole-region
heuristic harmony can softly bias custom mode when enabled; automatic full-band
mode disables this bias. This is not reliable whole-melody/voice-leading planning.
A sustained accompaniment note can conflict with a later melody event, as found
in the user MIDI. New accepted arrangements are appended, and existing parts
are not model conditions, so overlapping arrangement batches can add further
conflicts. The first arrangement can already be poor on its own.

No claim is made that shared MIDI encoding fixes accompaniment, that output
clamping would constitute learning, or that another small update count will
produce a usable composing system. Future training must be assessed on the
actual short-sketch sequential-accept task with long-loop/invalid-output checks
and listening-quality acceptance kept separate. Current models are unaccepted.
