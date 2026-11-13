# v151 — source-derived repeat traversal map

2026-11-13. Source-only research: zero model queries, optimizer updates, TRAIN admissions or installed Studio changes. This addresses v150's failed Global-versus-Voice repeat gate; it does not claim that repetition or musicality is solved.

A restricted parser now reads the actual skip-only Global music: exact rational durations, dotted skips, multipliers, two-pass volta repeats and two explicit alternative endings. Unknown commands, pitched music and unsupported repeat counts are rejected. It neither guesses bar counts from a MIDI tail nor edits source notes. All eight existing candidate movements fit this restricted grammar. Original files remain unchanged.

The traversal maps native source intervals to performed intervals. Contiguous source intervals are merged before checking jumps, so a long note crossing an ordinary internal skip boundary is not falsely rejected. Each original played attack receives its source index and mapped onset; both members of simultaneous attacks are retained. Every genuine jump boundary is checked against held MIDI note intervals: no note straddles a jump in this candidate. This is an attack-index projection, not a tie/duration/voice renderer.

|Movement|Written quarter length|Planned performed length|Native attacks|Mapped attacks|
|---|---:|---:|---:|---:|
|1|104|192.25|536|1007|
|2|96|192|380|760|
|3|240|480|476|952|
|4|240|480|955|1910|
|5|99|192|268|527|
|6|153|288|299|569|
|7|272|544|533|1066|
|8|272|544|554|1108|

A separate verifier uses manually read rational section/ending endpoints from the original Global declarations, not the parser's emitted section tree. It reconstructs all 7899 mapped attack records and performed lengths exactly. Four new unit tests cover section repeats, first/second endings, rational dotted durations/comments and rejection of unsupported syntax. The full suite passes 555 tests.

## Remaining gate

`compiler_note_performance_verified` and `training_ready` remain false for every record. The current artifacts describe where real source notes would occur; they are not rendered source Voice music and are not new training rows. Next, apply verified source boundaries to original Voice music while preserving written notes, chords, rests, ties and clock state, then independently compare the compiler's actual played attacks to this frozen map. If exact source segmentation is unsupported, stop that candidate rather than clip notes, copy whole files, synthesize successors or loosen the admission gate. Melodic-role and broader-work gates also remain open. No new musicality/latency claim, installer or background job.
