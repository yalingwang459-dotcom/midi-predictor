# v105–v106: verified source expansion, followed by a matched data trial

The v104 failure review found two different same-pitch failures: one descending for 44 attacks before settling at MIDI 1, the other repeating MIDI 76 from the first prediction for all 96 attacks. This does not establish a single cause or justify an F5-specific ban, a repeat ceiling or forced reversal. Instead of another immediate input feature, this step expands verified actual source coverage.

## Source edition and exact admission (v105)

All 62 source files of Georg Kopprasch, *60 Studies for Low Horn*, Op.6, were archived from Mutopia revision `2144afd6f52d56c5b6995b8b589ef1268b3139f0`. This is Jay Anderson's **CC BY-SA3.0 edition**, with original attribution/license headers and a separate provenance file retained. The old composition is not used as a reason to relabel the edition Public Domain. This remains attributed personal research, without production admission or commercial-model clearance.

The book contains 60 named study scores, 6 articulation examples and 1 rest-only score used solely to number MIDI filenames. Explicit source-variable references map every study to its score. Observer-only Staff IDs identify streams; they add only zero-time audit track names. All other MIDI messages, delta times, track structure and tick resolutions are identical in all 61 MIDI pairs. No voice is selected by highest pitch, shortest duration or apparent melody role.

Official convert-ly conversion was repeated independently for all 62 files. Two obsolete auto-beam-layout procedures are compatibility shims returning empty zero-duration music. The original compiler still emitted MIDI despite those layout errors; all 61 of those MIDI outputs are message-for-message identical to the successful compatibility build. Originals, converted text, logs, failed-check evidence, all compiler MIDI files and the tagged exact-event export are preserved.

The whole-study admission result is:

| Result | Whole studies |
|---|---:|
| Exact current codec and sounding-pitch checks passed | 34 |
| No explicit horn-in-F transposition; convention unresolved | 12 |
| Ties require separate resolution | 6 |
| Main-clock gap or overlap unresolved | 2 |
| Chords or simultaneous notation events | 3 |
| Compiler MIDI is polyphonic | 1 |
| Multiple compiler voices in the whole study | 2 |

Only admitted studies have an explicit `\transposition f`; their complete attack lists match the compiler MIDI at written pitch minus 7 semitones. Both original written events and concert-pitch events are retained. The 12 ambiguous-pitch studies are not silently shifted or used at written pitch. Unsupported whole studies remain intact and excluded, rather than cropped, rounded, flattened or repaired.

The 34 admitted studies supply **11416 unique exact next-attack rows**. Every row was independently regenerated from its original source sequence, with the same up-to-64 observed notation events, actual next target, rational intervening rests and observed clock. All 34 studies share **one collection split group**. They are not 34 independent composers, style domains or untouched validation works. The entire new collection stays on the training side.

The source pattern audit is descriptive only: no admitted whole study has a 24-same-pitch run or a 2–8-attack pitch pattern spanning 24 attacks. This is not an aesthetic certificate, a rule forbidding shorter motifs, or a filter selecting attractive generated examples. Educational horn repertoire does not establish general solo melodic quality or cross-style coverage.

## Matched data trial (v106)

Both v104 register seeds 17 and 29 at their fixed 1536 endpoint initialize the new trial. Original non-timing weights are copied exactly. Existing timing-head rows are copied **by semantic label**, because a new 1/6-quarter duration and eight wait values must be represented exactly. Both arms share 12 duration classes and 14 wait classes (including UNKNOWN), and **29675 parameters**.

New timing rows have trainable zero weights/bias at initialization. Existing raw class logits are preserved; adding output classes changes softmax normalization and can change initial decisions. The new shared baseline is reported rather than pretending it is an identical complete probability distribution to v104. No source timing value is rounded to an old class or clipped. Both arms start with the same complete model hash and fresh independent AdamW states, lr 0.001, weight decay 0.01, clip 1; optimizer state is explicitly reset for this experiment.

The only planned data change is the supplementary half-batch:

- Both arms replay exactly the same 64 old TRAIN rows at every update.
- Control adds 64 more old TRAIN rows; expanded adds 64 new TRAIN rows.
- Each stream traverses deterministic shuffled complete passes, carrying tails across boundaries to keep every batch exactly 128. No partial-batch weight or sample-count difference is hidden.
- Each arm receives 512 updates and 65536 total row exposures. The expanded arm sees 32768 old and 32768 new rows; the control sees 65536 old rows. Reduced total old exposures and new content are deliberately coupled by this substitution; this is not a claim that only unique-work count changed.
- Both seeds and fixed 0/256/512 milestones are reported. No favorable seed, checkpoint or example is selected. Four arms contain 2048 new optimizer updates in total.

All 19073 source rows retain exact causal inputs. The old two-work held-out split and the same 21 raw 96-attack regression prefixes per seed are unchanged. Actual prediction remains one next attack, from observed/generated input only, with raw argmax and the original physical MIDI 0–127 mask. There is no source-memory retrieval, pitch penalty, repetition cap, output correction, candidate reranking or trial-based retry. New data and new timing labels are training-only supervision, not future inputs.

Metrics include source match on old TRAIN, new TRAIN and old validation separately; long same-pitch runs; persistent pitch cycles; MIDI-boundary cases; and timing-codec stops. These are not musicality scores. Reused validation/prefixes cannot support an untouched generalization claim. Further source breadth and listening may still be needed even if a structural count improves.

## Verification and reproduction

The source verification report checks 62 repeat official conversions, 61 observer musical-message comparisons, 61 pre-compatibility MIDI comparisons and 11416 exact reconstructed rows. Unit tests verify semantic head remapping/unchanged old logits, independent model copies and exact-size sampling without dropped tails. The training audit verifies all checkpoint hashes, full optimizer counters, matched model initialization and replay schedules, and the exact exposure counts. Saved-weight verification replays all new snapshots and the two shared initial models.

```bash
python scripts/expand-horn-studies-v105.py
python scripts/verify-horn-studies-v105.py
python scripts/train-horn-expansion-v106.py
python scripts/audit-horn-expansion-v106.py
python scripts/verify-horn-expansion-v106.py
python -m unittest discover -s training/tests
```

Runners refuse to overwrite completed archives. `--resume-precompile` verifies cached source/conversion hashes after precompile gate failures; `--resume-compiled` requires byte-identical input scripts and successful compiler logs before reusing outputs. The source compiler evidence archive restores `horn-studies-v105/` under `training/runs/` for independent verification. The early failed structural assumptions were corrected before any dataset was admitted or model trained:67 scores are not 60 studies, example variables may precede study variables, the book contains an empty numbering MIDI, and some complete scores create multiple voices. These rejected checks are preserved.

Source-stage production flags remain false; the separate v106 report explicitly records authorized research use of the new collection. No installed Studio, production weights, desktop routing or installer changes are made.

## Results

Each row combines two seeds, 42 raw 96-attack trajectories. `0` is the new common timing-vocabulary baseline, not an assertion of identical probabilities to v104.

| Trial updates | Supplementary data | Long same-pitch cases | Persistent pitch-cycle cases | MIDI-boundary cases | Mean old-validation pitch accuracy | Mean new-TRAIN pitch accuracy |
|---|---|---:|---:|---:|---:|---:|
| 0 | old_only | 2/42 | 16/42 | 14/42 | 23.55% | 30.10% |
| 0 | expanded | 2/42 | 16/42 | 14/42 | 23.55% | 30.10% |
| 256 | old_only | 2/42 | 23/42 | 7/42 | 22.89% | 29.58% |
| 256 | expanded | 1/42 | 15/42 | 12/42 | 24.15% | 34.43% |
| 512 | old_only | 2/42 | 19/42 | 15/42 | 22.74% | 29.20% |
| 512 | expanded | 2/42 | 10/42 | 15/42 | 25.52% | 36.94% |

At the fixed endpoint, new-source training improves mean old-validation next-pitch accuracy from 22.74% in the matched control to 25.52%, and persistent-cycle cases fall from 19 to 10. Both seeds show fewer persistent cycles. New-TRAIN source fit also improves. However, long same-pitch cases remain 2/42 in both arms, and MIDI-boundary cases remain 15/42 in both arms (with differing individual failures). All trajectories complete without UNKNOWN-timing stops. This is partial source-learning/regression progress, **not** resolution of repetition, register drift or musicality. No seed or intermediate checkpoint is promoted.

426 unit tests pass. The independent source check regenerated all 11416 rows. Eight trained model/optimizer archives and matched replay/exposure counts pass their audits. Thirty saved-weight raw trajectory replays, including the two common initial models, reproduce exactly; all 19073 source input/target rows pass verification. Weights, optimizer states, RNG, source edition/compile evidence and every raw trial result are preserved. Studio remains unchanged.

Metadata note: the initial protocol inherited several obsolete descriptive fields/counts from older experiments. The corrected current protocol and runner now whitelist stable source references and specify v106 descriptions explicitly. The original protocol and a correction record are archived. No initialization, training data, timing vocabulary, optimizer setting, source schedule, checkpoint, metric or selection decision was changed by this documentation correction; the original optimizer archives remain unchanged.

Case identity matters: at the endpoint, control seed 17 fails prefixes 18 and 19; the expanded arm fails 17 and 18. Prefix 19's 96-same-MIDI-76 failure disappears, but prefix 17 introduces 61 same-MIDI-69 attacks and prefix 18 still reaches 52 same-MIDI-0 attacks. Seed 29 has no 24-same-pitch failure in either arm. The unchanged 2/42 total must not be interpreted as either total resolution or exactly the same two failure traces. A separate case-transition report retains every milestone. Old-TRAIN pitch fit also decreases from mean 55.56% in the control to 50.92% with the mixture; the new data is not uniformly better on every source-fit metric.
