# v319/v320: readout trainability versus full-corpus generalization

2026-11-26. **No model is qualified. Studio unchanged.** v319 is a disposable capacity diagnostic; v320 is a separate candidate comparison. Do not count small-panel memorization as musicality or deployment progress.

## v319: can the fixed representation/readout fit selected TRAIN examples?

Select96positions without using predictions:16per domain (old vocal/new Torinesi) and class (repeat exit/genuine repeat/background), all observed length16, unique raw-prefix gold label across all9315TRAIN positions and distinct frozen cue feature vectors. The same48ordinal-spaced oldTRAIN one-note anchors are forwarded in all arms. No development examples or MIDI sampling. Start from the same original known-NoteOn parent; train only pitch projection, AdamW defaults, clip1, eval mode, full batch144, fixed1000updates per arm. No stochastic seed replications are claimed for this deterministic full-batch test.

The three arms are CE atLR1e-4, CE atLR1e-3, and CE+anchorKL1 atLR1e-3. KL effect is compared at1e-3; the design does not test the missing KL-at1e-4cell. This is not an exact reproduction of v317: selected examples are balanced and each repeats1000times, unlike the full source sampler. The feature matrix has affine rank96 (double precision), min singular value0.02539 and max80.7629; this is ancillary information, not a general capacity certificate.

| Diagnostic arm | Correct before/96 | Correct at100/96 | Correct at1000/96 | Final CE | Final48anchor KL | Anchor top1agreement/48 |
|---|---|---|---|---|---|---|
| CE,LR1e-4 | 35 | 96 | 96 | 0.000055 | 1.458906 | 8 |
| CE,LR1e-3 | 35 | 96 | 96 | 0.000002 | 7.613955 | 26 |
| CE+KL,LR1e-3 | 35 | 96 | 96 | 0.000004 | 0.000036 | 48 |

The current representation/readout is not inherently unable to fit these96unambiguous examples. At the tested higher LR, KL retention and fitting them are compatible. This does not establish capacity for all9315positions, generalization, rhythm, native rollout quality or whole one-note retention. The probe weights are explicitly diagnostic-only and never installed.3000diagnostic optimizer updates are separate from the4000candidate updates below.

Every diagnostic update/loss/curve point and final optimizer buffer/weight tensor is independently reexecuted exactly. Final head+optimizer/resume states for all three arms are archived with round-trip hashes, marked non-deployable. Parent and feature caches remain external; not a full-workspace backup.

## v320: matched full-corpus rehearsal trial

Use all currently admitted9315TRAIN source positions, not the96probe subset. No new pieces or corpus expansion are claimed. Two arms×two seeds17/29×1000updates=4000candidate optimizer operations. Fixed final1000, no intermediate/development-based selection. Both arms share original-parent initialization, known-NoteOn/last-velocity-copy task, cached causal features, frozen reader/timing, pitch headLR1e-4, CE129+KL1, AdamW defaults, norm clipping1,4training/1native threads.

Each update forwards96inputs:48supervised targets plus48oldTRAIN one-note parent-soft-distribution anchors. Common24supervised positions are12old+12new from full shuffled source streams, with two occurrences of each observed length per domain. Extra24are also12/domain, always length16: the uniform control samples all TRAIN positions; rehearsal samples6exits+6genuine continuations per domain. Both arms use the same common/anchor draws for each seed. Gold repeat classes select training supervision only, never inference inputs. No pitch cap, reroll, penalty, clip, or invalid-output repair.

All source positions are eligible; six cached histories per position do not imply every view was trained. Each model receives48000supervised queries and48000soft anchors. Full-source class exposure (descriptive at short lengths) is:

| Seed/arm | Background | Exit | Continue |
|---|---|---|---|
| 17 uniform | 45750 | 1174 | 1076 |
| 29 uniform | 45779 | 1161 | 1060 |
| 17 rehearsal | 22882 | 12580 | 12538 |
| 29 rehearsal | 22901 | 12574 | 12525 |

Both arms change budget/history mix/anchor coverage relative to v317; do not attribute their difference from v317 solely to one change. The matched uniform/rehearsal comparison isolates their extra24selection under this new design. All old development/Rieding examples remain excluded from training. v317matched parent source/native controls are reused unchanged under the identical task; no parent training is counted.

## Fixed-final development and rollout results: rejected

Counts are correct next-source pitches for vocal1240targets and Rieding527per length. These are not musicality judgments.

| Model | Vocal1 / 2 / 16 | Rieding1 / 2 / 16 | Primary80 Same4 / Same8 / alternating8 | Short30 Same4 / Same8 / alternating8 |
|---|---|---|---|---|
| Matched parent | 291 / 269 / 403 | 28 / 70 / 187 | 8 / 3 / 2 | 3 / 0 / 0 |
| Uniform17 | 279 / 317 / 390 | 29 / 87 / 156 | 16 / 4 / 0 | 7 / 1 / 0 |
| Uniform29 | 276 / 302 / 381 | 29 / 84 / 161 | 11 / 3 / 0 | 7 / 0 / 0 |
| Rehearsal17 | 276 / 298 / 332 | 33 / 104 / 145 | 40 / 15 / 1 | 9 / 3 / 1 |
| Rehearsal29 | 271 / 292 / 336 | 31 / 75 / 139 | 34 / 9 / 1 | 7 / 2 / 0 |

Old vocal length16 exits improve from parent8/62 to14/62in both rehearsal seeds; wrong-same exits fall from41/62 to22/62. However genuine continuations46/63fall to32/34, and background349/1115falls to286/288. Native long same-note loops become markedly more frequent. Every candidate has one raw nonpositive-duration rejection, left unmodified; all110cases remain in denominators, and incomplete cases fail qualification. Partial-case loop flags are descriptive, not a successful outcome.

Both rehearsal seeds fail source retention, continuous rollout and completion criteria, including the same-seed uniform control comparison. No favorable single metric or seed is promoted. Repeatedly inspected development, narrow source mix and unknown Lakh pretraining overlap remain limitations. No fresh final test, human listening acceptance, commercial clearance or minimum-Mac latency certification occurred.

## TRAIN fit audit: learned examples do not establish generalization

Evaluate parent and all four final heads on all TRAIN positions at lengths1/2/16 using the same frozen cue features. Zero further optimization and no development queries in this audit.

| Model | OldTRAIN exit/173 | NewTRAIN exit/55 | OldTRAIN continue/113 | NewTRAIN continue/95 |
|---|---|---|---|---|
| Parent | 16 | 4 | 85 | 77 |
| Uniform17 | 26 | 6 | 92 | 85 |
| Uniform29 | 21 | 8 | 90 | 85 |
| Rehearsal17 | 127 | 55 | 112 | 93 |
| Rehearsal29 | 138 | 55 | 109 | 95 |

Rehearsal fits all55newTRAIN exits and most oldTRAIN exits, yet the old-work development exits remain14/62and rollouts worsen. Thus this trial has progressed beyond the earlier inability to fit those examples, but not beyond the generalization problem. The data do not justify claiming that arbitrary further repetition of this objective will solve musicality or that model architecture is universally incapable. Broadening independent musical structure/source coverage and investigating representation/rollout mismatch are distinct next research questions, not already achieved improvements.

## Execution verification and backups

All4000candidate optimizer updates are independently replayed exactly, with source scores, final parameter deltas and optimizer buffers checked. All frozen TRAIN draw IDs/visible repeat contexts/anchor memberships are verified.10464accepted native pairs are structurally checked;4raw rejected timing pairs are preserved;384selected valid pairs are regenerated exactly. Remaining native trajectories are not independently regenerated.

Four final candidate heads+optimizer/RNG/next-trace-index files are archived with SHA manifests and extraction checks. Together with the three diagnostic probes, this session has7000actual optimizer operations, distinctly3000diagnostic+4000candidate, plus7000verification replays. Verification operations are not new training gains. Original parent/features and intermediate snapshots remain external. The matched parent is reused, not a newly trained control. No Studio files, model selection pins or installer were changed.
