# v166: causal next-attack research candidates

Op.50 generates851candidate successor examples from852source attacks. Inputs stop at the current attack and retain at most64written events, including already observed continuations/rests. They never extend through future current-note tie continuations. Written durations in input remain local written lengths. No source event is discarded from the audit archive.

Targets separately retain first written duration and total notated tied duration; future tie lengths are allowed as labels only, never inserted into visible inputs. If a target tie is incomplete at the visible file end, its total duration is unknown. The last observed attack is censored, not labeled END. These are new research schemas: the old nine-feature learner is NOT automatically compatible.

For815ordinary attack pairs, labels separately record attack-onset delta and actual intervening notated silence. A tied continuation contributes elapsed time but not silence; confusing these would manufacture rests. Independent checks using the existing full-source tie resolver match all851target durations and815ordinary timing pairs.23pairs contain genuine positive silence.36grace-adjacent pairs retain pitch/written labels but have unknown performance timing, not invented zero waits. This is source notation timing, not measured MIDI note-off timing.

All851current-attack event prefixes are truncated and re-encoded independently; visible tokens match. Four new unit tests cover future target-duration changes without input changes, current continuation invisibility, unknown grace timing and incomplete tie targets. Full regression:600tests pass. Actual source and compressed candidate hashes are in `reports/attack-examples-v166.json`; complete candidates/logs in `research-archives/attack-examples-v166/`.

No training/admission/model calls/Studio changes. No improvement in generated music has been demonstrated. Next gates: canonical work and historical split clearance, explicit train schema adaptation and controlled training with existing repetition/contour/rhythm regressions. Op.40polyphony and grace performed timing remain unsupported.
