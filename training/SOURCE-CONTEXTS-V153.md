# v153 — causal source-Voice context candidates

2026-11-13. Zero model queries, optimizer updates, TRAIN admissions or installed Studio changes. This converts v152's verified performed streams into candidate native inputs; it is not new weights or a musicality result.

All 12 note-bearing original Voice contexts remain distinct. The full source events and v149 nullable target contract are retained without selecting chord tops, deleting ambiguous members or labelling final events as END. Across 7539 performed source groups, 7235 have scalar input candidates and 7077 have unique next-source-Voice target candidates. Link statuses: 7077 unique, 269 current multi-pitch, 139 next multi-pitch, 42 tie-region and 12 final/censored. 304 unsupported current groups have no scalar input. 158 genuine partial observations start or resume after unsupported material; these are censored source suffixes, not phrase starts.

Inputs preserve actual positive-duration source rests/skips/multirests between contiguous notes. An unrepresented gap/overlap cannot be filled with an invented rest: it censors history, and an unrepresented target gap suppresses the target. Unsupported grace/tie/chord current groups clear scalar history. No source event is deleted from the retained contract. A unique structural Voice link does not prove a human-selected lead melody.

Each candidate input ends at its current real attack, retains at most 64 observed tokens and encodes the current nine-feature format: adjacent interval/missing sentinel, source role, log written duration, five observed meter/phase features and register. The first retained attack has no preceding interval; pitch zero is distinct from null target. Target pitch/relative pitch/written duration/wait are stored separately from input fields. No timing vocabulary or checkpoint is changed. Timing/placement at the current observed event is read directly from that event; future notes do not set past phase.

## Independent checks

The separate verifier reconstructs all 361167 feature vectors directly from source tokens and exact rational onsets/phase, verifies all 7235 inputs against retained source event fields, and compares all 7077 targets to the immediate actual source group. It physically removes later source events and rebuilds selected inputs: all 48 replays agree. Six unit tests cover future-pitch mutation, chord censoring without skipping, MIDI zero/null distinction, explicit rests, absent-gap rejection and 64-event interval reset. 564 total tests pass.

An initial verification attempt used a quadratic raw-event scan and was interrupted for performance; its log is preserved. The replacement uses an exact event-key index for the same comparisons, with no change to candidate data. Preparation and verification logs plus compressed full candidates are archived under `research-archives/source-contexts-v153`.

## Admission remains separate

These are candidate tensors, not 7077 newly admitted melody TRAIN rows. BWV1002 is one canonical work; repeat performances are repeated observations, not additional independent pieces. Original A/B labels are source Voice identities, not verified lead roles. Before optimization, declare the task scope and whole-work split, handle TRAIN-only timing vocabulary, compare against the preserved baseline with long-prefix/cold-start repeat, contour and rhythm regressions, and review source-Voice role selection honestly. Protected works and current TRAIN remain unchanged. No END/phrase/cadence labels or musicality certification were created. No background job is running.
