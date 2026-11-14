# Prospective development split and whole-line audit v186

The two-work v185 trial fit added Bach material but did not reduce raw feedback cycles. This stage adds source evidence and evaluates transfer before another optimization experiment. **No new optimizer updates or installed changes.**

The allocation protocol was written before model outputs were loaded. Existing Beethoven Romances/BWV1013 groups remain TRAIN; Quantz's Gieddes I17 Allegro (525 next-attack rows) and Foster's Slumber My Darling (107 rows) are prospective TRAIN candidates. The **entire Grieg Op5 collection** is assigned to development, represented here by No3's complete named vocal line (119 rows). No other edition or part of that collection should enter subsequent TRAIN. The existing v112 heldout sources and whole Boismortier Op40 reservation remain unchanged.

All three sources were historically used as TRAIN in earlier research. They are not historically untouched or a new final test. Current fresh v173–v185 weights were optimized on Op50/Bach only. This is a prospective development boundary for the current lineage. Development results may guide research, so they cannot subsequently be presented as blind evaluation. One Grieg work is insufficient to establish cross-style quality.

`prepare-cross-composer-v186.py` recompiles complete primary-line and full-score executed/unfolded wrappers with the current deferred Staff observer. All six baseline/observed MIDI pairs are identical. Each primary source line uniquely matches a full-score voice. Native attack pitch order, all 751 causal visible-head prefix checks, and old raw event identity pass. Foster's genuine tie chain is preserved. No notes are selected by pitch, deleted or cropped. Quantz repeat order retains the previously documented complete S1S1S2S2 witness. Source archive hashes and wrappers/logs/TSV/MIDI are retained.

These are **accompanied** flute/vocal parts, not evidence that each line works aesthetically as an unaccompanied instrumental melody. The original source role is stored with every candidate. The source edition Public Domain declarations and original pinned provenance remain in v120; no new source license inference or blanket rights certification is made.

## Development query results

Four frozen v185 checkpoints are evaluated on all 119 Grieg next-attack positions. No fitting, class expansion or output repair occurs. Each input contains only the prefix available at the current attack; 12 independent prefix/model queries match full-sequence causal queries. Labels and score arithmetic are independently recomputed from saved logits and raw source targets for every model.

| Grieg measure, mean of seeds17/29 | Op50-only | Op50+Bach |
| --- | ---: | ---: |
| Exact next-pitch accuracy, 119 positions per seed | 9.66% | 7.56% |
| Pitch cross entropy | 5.1021 | 3.5597 |

Lower cross entropy alongside lower top-one accuracy is a mixed result, not a musicality gain. No treatment benefit across composers has been established. Individual seed pitch accuracies: control13/119 and10/119; mixture14/119 and4/119. The small, single-work development set cannot support a style-wide conclusion or checkpoint selection.

All pitch/role/duration labels are covered. Silence-head coverage is **114/119**: rest values2 (two targets),11/2 (two),17/2 (one) are absent. Onset-head coverage is **116/119**: intervals13/2 (two),19/2 (one) are absent. Unknown labels are explicitly masked and counted, never replaced with class0 or added to the vocabulary from development. Conditional timing scores therefore do not measure full rhythmic coverage. Both additional TRAIN candidates fit the existing v185 timing vocabulary without changes.

The 650 existing tests pass. `verify-development-v186.py` independently checks all476 source query labels/masks,20 head scores,raw argmax outputs and unchanged checkpoint hashes. This is correctness evidence, not listening approval, latency certification or a loop solution.

Decision: preserve this negative transfer baseline and frozen groups. A next matched corpus trial can add the 632 verified Quantz/Foster TRAIN positions while excluding Grieg Op5, keeping per-work exposure and raw rollout failures explicit. Do not promote v185 or claim that more training alone solved musicity. Studio/backend and installers remain unchanged.
