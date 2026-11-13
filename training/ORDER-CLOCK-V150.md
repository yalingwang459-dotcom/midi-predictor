# v150 — source clock correction and failed repeat-realization gate

Research date: 2026-11-13. No predictor queries, optimizer updates, TRAIN admissions, installed Studio changes or installer. This is a source audit, not a musicality improvement.

The eager notation observer can read a note before parallel Timing settings propagate at the same musical instant. A minimal two-voice witness reports the first note as 4/4, phase 0 although the source specifies 2/2 with a sixteenth pickup. The new candidate-only observer queues events and reads metadata at `stop-translation-timestep`: the first note correctly has 2/2, phase -1/4 quarter. It consults no later timestep. Baseline/eager/deferred MIDI and pitch, duration, onset and grace fields agree exactly. Existing training data and observers remain unchanged.

All eight original BWV1002 candidate movements were compiled in native and named-score-unfolded forms. Sixteen baseline/observer MIDI pairs agree, and all eight native outputs agree with v148. Independent parsing checks every 13-column notation record against the explicitly declared meter and pickup-derived phase, with no clock mismatch. Eleven native note metadata records change (seven movements one each, Sarabande four); all non-clock fields remain unchanged. Preserve all 4010 written note heads and 4001 played attacks; do not equate these counts or assert a new tie codec.

## Repeat traversal is NOT verified

The separately copied score wrappers receive only `unfoldRepeats`; original music bodies remain byte-identical. Compilation succeeds, but independent per-track MIDI note-message comparison shows that every note message is unchanged in all eight movements. Only track end times lengthen: 104→192.25, 96→192, 240→480, 240→480, 99→192, 153→288, 272→544, 272→544 quarters. Repeat constructs are in parallel Global timing music, while pitched Voice bodies contain no repeat/alternative constructs. Therefore compiler execution of timing repeats is not proof of correctly repeated note performance. Do not admit this candidate, infer returns from the longer silent tail, copy whole movements, or flatten alternatives into fabricated successors.

Full causal model-context encoding is deferred until performed-order semantics are resolved. v149 links remain structural source-voice candidates, not certified melodic targets. Source A/B identity is not a verified melody role, and this single work is not cross-style coverage. Phrase/cadence labels remain absent.

## Verification and next gate

`check-clock-witness-v150.py`, `prepare-order-clock-v150.py` and the independent `verify-order-clock-v150.py` preserve compiler outputs, traces, original hashes, separate wrapper edits and both failed/successful evidence under `research-archives/order-clock-v150`. Reports retain the failed admission gate explicitly. 551 tests pass. Unit tests include actual compiler repeat/alternative execution and same-timestep clock/grace regressions.

Next work must establish a source-supported traversal mapping between the Global repeat tree and every actual Voice, including alternative endings and tie boundaries, with independent played-note verification. If a mapping is ambiguous, keep that source quarantined and seek a better encoded source. Do not weaken the gate into a post-hoc local-segment experiment or rerun blind optimizer sweeps. No background task is running.
