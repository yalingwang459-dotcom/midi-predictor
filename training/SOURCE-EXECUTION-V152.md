# v152 — original Voice music execution matches the frozen traversal

2026-11-13. Zero model queries, optimizer updates, TRAIN admissions, installed Studio changes or installer. This resolves the narrow candidate performed-note-order gate from v150/v151; it does not resolve neural repetition or establish musicality.

A conservative LilyPond music-object slicer deep-copies original music objects within source-supported boundaries. It recurses through sequential, simultaneous and element wrappers, preserving contained chord/notation objects. It rejects a boundary inside an unsupported duration-bearing leaf instead of clipping that note. Exact source intervals come from the frozen v151 traversal, not a newly generated melody. At each section the original named A/B Voice is retained; the original skip-only Global is unfolded alongside the real source Voice slices. All 19 original source files remain hash-identical. No MIDI projection is substituted for original notation.

Initial three single-voice pilot compilations (movements 2/4/6, 3239 played attacks) are retained separately. The final eight compilations preserve all original source Voices, the Global declarations and original MIDI tempi. Every baseline/notation-observer MIDI pair matches exactly.

## Independent verification

The separate verifier rebuilds original and performed notes directly from per-track MIDI note-on/off messages, without the production MIDI-group reader. All **7899** actual played attacks match the frozen source mapping in pitch, onset, held duration and velocity. It independently parses raw 13-column notation traces and maps native original written notes through the frozen source intervals. All **7915** written note heads match in source Voice ID, pitch, onset, written duration and grace offset. Every written note has the source-declared meter and the correct pickup-aware modular phase at its actual performed onset. Written note heads and played attacks remain distinct because tied notation is not a new attack. No source chord member is selected away.

558 tests pass, including three new slicer tests: argument validation; actual compiled chord/rest/tie preservation through reordered source intervals; rejection of a slice through a held duration-bearing note. Full source/output/log/TSV evidence is archived under `research-archives/source-execution-v152`. Reports preserve all eight outcomes.

Compiler warnings are retained, not treated as an error-free engraving certification: duplicate pickup events in movement 8, source Voice positioning warnings in movement 5, and four bar-check warnings at 1/16 across baseline/observed output. Exact played-note and every-note clock verification passes despite these warnings; non-note clock/control semantics and visual engraving are not thereby certified. Do not suppress source warnings or claim a complete general-purpose LilyPond editor.

## Remaining admission gates

`performed_note_order_verified=true` is limited to these eight reviewed candidate movements. `training_ready=false` remains: source-voice identity is not a verified lead-melody role, chords/tie ambiguity need the explicit nullable target contract, every causal model input needs verification (including rests/control timing and section-jump state), and broader independent work coverage is still absent. Do not turn crop boundaries into phrase/END labels, skip chords, or label generated histories with source successors. Existing TRAIN and all protected evaluation works are unchanged.

Next work: apply the source-voice target contract to these actually performed notation streams, then verify causal history encoding and ambiguity masks before any training admission. This is a data prerequisite, not a claim that the old model has improved. No background work continues after the turn.
