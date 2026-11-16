# v193/v194: verified source expansion and matched continuation

2026-11-16. Completed source audit and actual training after the v192 auxiliary
pilot failed acceptance. Studio and installed weight pins are unchanged.

## Additional source admission

Three Playford Division Violin melodies (02, 04, 23) plus Purcell *Cold Song*
add four works to the current four-work lineage. The Playford collection is one
TRAIN group, the entire Purcell opera another; do not count them as four
independent held-out collections. All selected typesetter editions declare
Public Domain and retain source/header attribution at pinned Mutopia revision
2144afd6f52d56c5b6995b8b589ef1268b3139f0. These are historically TRAIN candidates,
not newly acquired blind material. They are accompanied violin/vocal melodies,
not automatically certified unaccompanied instrumental repertoire or cross-style
coverage. No highest-note extraction or user MIDI was used.

Official convert-ly plus compiler unfolding of explicit source repeats preserves
all original notes and named voices. Historical `context GrandStaff` roots were
handled with insert-only `unfoldRepeats` at verified score roots. All ten
baseline/observer MIDI pairs agree exactly. Each isolated complete named line
matches the whole original score where re-observed; Purcell also retains its
previous unique full-score identity proof. All isolated MIDI attack pitch orders
agree with the causal source histories. Source compiler evidence is archived.

| Added melody | Genuine next-attack positions after explicit-repeat execution |
| --- | ---: |
| Playford 02 | 1029 |
| Playford 04 | 559 |
| Playford 23 | 1076 |
| Purcell Cold Song | 168 |
| Total | 2832 |

These are source positions, including genuine performed repeats, not 2832 new
pieces. Current training coverage grows from 5265 positions/four works to
8097 positions/eight works. Grieg Op5 development, fresh v112 reserved families
and all Boismortier Op40 remain excluded from optimization.

## Controlled training

512 actual optimizer updates: seeds17/29, four-work control versus eight-work
expansion,128updates/run,64queries/update,AdamW0.0003,clip1. Both use the same
v191 control parents, fresh matched optimizer, shared expanded timing categories
and common old-source query IDs. Four-work control takes16queries/work; expanded
training takes8queries/work over8works. Thus expansion reallocates half of the
old-work exposure, with equal total query/update budget, not equal old-work
exposure. Both seeds/fixed final checkpoints retained; no winner selection.

Only TRAIN adds duration4, waits5 and8, and onset spans11/2 and9. Both arms share this
vocabulary, copied old head rows and zero-initialized appended rows. All24tested
initial pitch queries equal the parent exactly; old timing logits agree within
numerical precision. This is not a claim that appended categories preserve the
entire initial timing softmax. Core inference grows by245parameters to29645;
no auxiliary runtime heads, output caps, forced exits, reranking or note repair.
All676regression tests passed. Final Adam step counters independently verify
128updates/run,512total.

## Fixed-final results: mixed, not accepted

| Diagnostic | Four works | Eight works |
| --- | ---: | ---: |
| Old-source paired complete48 probes | 55 | 55 |
| Old-source paired alternating8 | 13 | 8 |
| Old-source paired same8 | 0 | 6 |
| Added-source paired complete48 probes | 29 | 29 |
| Added-source paired alternating8 | 10 | 5 |
| Added-source paired same24 | 0 | 2 |
| Synthetic single-note cold probes | 24 | 24 |
| Cold complete96 | 18 | 19 |
| Cold same24 | 0 | 2 |
| Cold alternating8 | 8 | 8 |
| Cold neighboring-pitch alternating8 | 4 | 6 |
| Development pitch accuracy | 15.55% | 16.39% |
| Development duration accuracy | 42.02% | 57.14% |
| Development onset accuracy | 43.53% | 59.48% |

Development is one119-query Grieg melody with historical exposure in older
research. Timing coverage is identical across arms:119duration,114silence,
116onset; other categories remain explicitly unknown/masked. These numbers do
not establish listening quality, phrase structure or cross-style competence.
The original parent mean pitch accuracy was16.81%, so the expanded result is
not an accuracy improvement over that parent. Source fit shifts from old works
(37.88%→34.87%) toward the new works(19.49%→24.63%).

Single-note cold starts48/55/60/62/65/67/69/72/74/77/79/84 are synthetic diagnostic
inputs, not TRAIN labels or new pieces. F5(77) remains unacceptable: expanded
seed17 ends in83/84alternation; expanded seed29 alternates earlier and later
hits the pitch boundary. Invalid raw outputs are failures, never silently
clipped. Periodicity flags alone are not universal bans on legitimate trills,
repeats or scales. Expansion improves some timing/source metrics but trades
some A/B cycles for long single-note loops. **Not promoted; no installer.**

## Recovery

Both original v191 parent model/optimizer checkpoints, all four finalv194
model/optimizer states, four safetensors inference exports, exact shared timing
vocabulary and entry SHA256 values are preserved in
`training/research-archives/expanded-corpus-v194/recoverable-checkpoints.tar.gz`.
All archived entries were verified. Raw source/feedback/cold traces and frozen
protocols are retained. Intermediate32/64/96checkpoints remain in this workspace.
