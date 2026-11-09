# v110–v111: establish a conditional-count reference, then test recurrent capacity

Repeated readout/loss changes have not resolved free-running degeneration. This step first asks whether the current neural predictor improves on simple local interval statistics, rather than assuming another module or more updates is justified.

## v110: frozen conditional-count reference

Fit only to the same 5984 old TRAIN and 11416 new TRAIN positions. No validation event is counted. Unique positions are weighted to a total mass of 17400, split 8700/8700 between old and new cohorts, matching v106's recent 50/50 mixture without pretending repeated epochs are independent source observations. Neural checkpoints have a longer historical training trajectory and richer inputs, so this is a reference baseline, not a matched optimizer/architecture experiment.

The predefined orders are 0,1,2,4 observed pitch intervals. Every order is reported; no order or smoothing coefficient is selected on validation. The unigram has one unit of uniform prior mass over 255 interval classes. A seen suffix interpolates its counts with the lower-order distribution using prior mass 8. Unseen suffixes back off. At most the same last 64 notation events are read; only actual observed attacks determine intervals. Physical MIDI support is conditioned exactly as in the neural output mask. There is no pitch-specific ban, repeat ceiling, preferred direction, temperature, output sampling or source continuation path.

The count model stores conditional counts, not an advancing original phrase. Local ngram generation can still accidentally regenerate training fragments; this is not a creativity claim or a proposed retrieval-based product. Source edition/provenance and personal-research scope remain unchanged.

One-step pitch accuracy/NLL, mode repetition fraction, mode confidence and per-work results are reported on old TRAIN, new TRAIN and the reused two-work validation set. The neural models are the fixed v106 expanded endpoints, seeds 17/29. These have richer observed role/duration/register/clock features. The shared count model is not two independently trained statistical models.

In raw 96-attack research rollouts, only the pitch policy is replaced. Original frozen neural role/duration/wait heads and clock mechanics are retained for each seed and see the actual resulting self-fed prefix. Thus this is explicitly a hybrid pitch-policy baseline, not a complete new event generator or an app change. All neural-only rollouts must reproduce their original parents exactly; weights are SHA256 checked before/after. All orders and seeds are kept. Thirty cold-reloaded count/neural cases reproduce exactly, and reloaded validation metrics match.

At validation, order 4 counts have 28.87% pitch accuracy, above the neural mean 25.52%, but worse pitch NLL (3.231 vs 2.889). Order 4 also has 20/42 persistent-cycle cases versus neural 10/42, despite fewer boundary cases (10 vs 15) and the same 2 long same-pitch cases. Orders 0 and 1 have no 24-same-pitch case but cycle in all 42 trajectories, illustrating why eliminating that one metric is not a solution. This is not a statistical-model promotion or evidence that neural probability modeling is uniformly worse. The neural model's limited local-match accuracy motivates a capacity hypothesis; these baselines do not prove it.

## v111: a larger recurrent state, with a preserved warm-start function

Compare GRU hidden 48 and 128, **29675 vs 102475 parameters**, with the same embedding sizes, source data, timing vocabulary, role/register/clock input, next-attack loss and raw argmax/physical-MIDI-bound decoder. Parameter storage remains small; that does not certify total app RAM or Mac latency. No data or musical output rules are added.

Both widths initialize from both fixed v106 expanded parent seeds, without using rejected v107/v109 weights. Old 48 units are copied into each of the reset/update/candidate gate blocks. Extra-unit-to-old-unit recurrent columns and extra output columns are zeroed; new units keep seeded standard initialization. This preserves the parent function mathematically. Different GRU widths can differ slightly in float accumulation, so a forward tolerance is tested; **all source-validation decisions, per-work counts and all21raw 96-attack parent rollouts must nevertheless match before any arm trains**. Both seeds and both widths pass these checks before the first optimizer update.

Each arm receives a fresh independent AdamW optimizer, lr 0.001, decay 0.01, clip 1; parent optimizer moments are reset in both widths. The same source streams reconstruct/check the first 512 v106 batches and then continue 512 exact 128 row batches (64 old/64 new). Trial optimizer counts 0–512 are deliberately distinct from source-stream counts 512–1024. All fixed 0/256/512 trial checkpoints and both seeds are retained: 2048 new optimizer updates total. No best seed/checkpoint selection is allowed.

This tests the larger-state package under one fixed budget, not whether all larger models would work, whether size is the unique cause, or whether more source match means better music. Added neurons and different gradient allocation are inherent to this intervention. The reused two-work roster is a regression assay, not an untouched generalization/listening evaluation.

Tests check initial functional agreement, exact small-model restoration, isolated tensor copies, zero initial extra output columns, conditional-count interpolation, physical bounds, real repeat allowance and count serialization/cache isolation. The independent verifier reloads all 12 initial/trained weights and validation metrics, checks 8 optimizer archives/counters/source schedules and 36 raw replay cases, and records whether extra output columns learn nonzero values. An optional warm Linux CPU tensor-forward timing excludes encoding, process startup, app/IPC/audio and is explicitly not a Mac 500ms claim.

```bash
python scripts/audit-interval-baselines-v110.py
python scripts/verify-interval-baselines-v110.py
python scripts/train-gru-width-v111.py
python scripts/verify-gru-width-v111.py
python -m unittest discover -s training/tests
```

Completed archives are not overwritten. Count baselines and capacity trials are research-only; installed Studio, routing and production weights remain unchanged.

## v111 results

Each row combines both seeds and 42 raw 96-attack regression trajectories. All arms share the same initial decisions.

| Trial updates | GRU width | Long same-pitch cases | Persistent pitch cycles | MIDI-boundary cases | Mean held-out pitch accuracy |
|---|---|---:|---:|---:|---:|
| 0 | 48 | 2/42 | 10/42 | 15/42 | 25.52% |
| 0 | 128 | 2/42 | 10/42 | 15/42 | 25.52% |
| 256 | 48 | 4/42 | 16/42 | 15/42 | 25.43% |
| 256 | 128 | 1/42 | 23/42 | 17/42 | 26.30% |
| 512 | 48 | 2/42 | 11/42 | 19/42 | 25.55% |
| 512 | 128 | 1/42 | 21/42 | 9/42 | 25.97% |

The wider model improves source fit, reduces long same-pitch cases from 2 to 1 and boundary cases from 19 to 9 compared with the same-budget small control. However, persistent pitch cycles increase from 11 to 21, worsening in both seeds. This is a tradeoff, not an overall musicality or completion solution. Relative to the original parent (2 same-pitch, 10 cycles, 15 boundary cases), wider generation has substantially more cycling. No weights are promoted. The fixed 512 update expansion budget does not establish that every larger model or longer schedule must fail.

Linux CPU warm preencoded-forward medians are about 0.53–0.61ms for width 48 and 0.63–0.72ms for width 128; P95 ranges about 0.96–1.06 and 1.12–1.41ms respectively. These measurements exclude feature encoding, model/process startup and app/IPC/audio. They do not certify latency or memory usage on a minimum MacBook. Parameter counts and timing indicate only that this prototype remains small; failed musical behavior is the blocking result.

440 unit tests pass. All 12 initial/trained model validation re-evaluations reproduce exactly; all 8 fresh optimizer archives/counters/source schedules pass. 36 saved-weight raw replays match exactly, plus 30 cold count/neural baseline replays in v110. Added wider output columns learn nonzero weights, but this is not aesthetic evidence. All models, optimizer/RNG states, source schedules, fixed milestones, case diagnostics and failed outputs are preserved. Studio remains unchanged.

The forward timing inputs are the fixed first 32 validation prefixes at their actual observed lengths, repeated three times after warm-up. They are not a worst-case full-window or end-to-end application benchmark.
