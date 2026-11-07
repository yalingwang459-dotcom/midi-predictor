# v104: learn from observed absolute pitch, with a matched zero channel

v103 adjacent intervals reduced long same-pitch runs but introduced MIDI-boundary drift. Both its old anchor-relative and adjacent-interval encodings discard uniform pitch translation. Before the physical output mask, they cannot distinguish a phrase from the same phrase moved to a different register. That is an intentional representation property, not proof that register explains all poor music or all repetition.

This follow-up supplies the already-observed MIDI pitch, normalized by 127, as one additional input coordinate at each observed attack. Silence supplies 0 with its original separate role. The comparison supplies 0 at every event. Both arms use the same enlarged model: GRU input 31 rather than 30, **29234 parameters in each arm**, a 144 parameter increase. No instrument-specific range, inferred key, desired contour, pitch ceiling, forced reversal, repeat penalty, output adjustment, sampler or source-memory path is added.

## Frozen matched continuation

- Start from **both** v103 adjacent models at 1024 updates, seeds 17 and 29. No seed is selected on loop performance.
- Restore all original weights and AdamW moments and step counters. The input matrix and its first/second moments receive exactly one zero column; no existing value is discarded. Restore independently per arm without mutable optimizer aliases.
- With the added column initially zero, both arms must reproduce original source metrics (NLL tolerance 1e-5) and **all 21 raw 96-attack trajectories** at the start. Identical enlarged initial model hashes are required within each seed.
- Add 512 updates per arm, 2048 new updates total. Same corpus, split, next-attack objective, batch 128, optimizer/clipping settings, deterministic shuffled schedule and original raw argmax/physical-MIDI-bound mask. Verify the first 1024 sampler prefix against the v103 checkpoint before adding updates.
- Keep every fixed 1280/1536 snapshot and report the 1024 baseline. No checkpoint/seed selection or favorable examples are substituted.
- The original eight observed feature coordinates, all targets, lengths and output anchors are identical across all 7657 rows; the ninth coordinate is the sole intervention.
- Clock arithmetic remains the original causal clock. Register is moved into the ninth network input column explicitly in the rollout adapter; initial raw trajectory equality and saved-weight replay check this path.

Tests verify the zero-column model/moment upgrade, old-output agreement, independent mutable state, signed-interval invariance versus absolute-register sensitivity, and unchanged zero-control features. The final audit checks full weight/optimizer archives and SHA256, exact step counters, matching schedules, zero control column/moments remaining zero, and nonzero learned register weights. The verifier reloads all 8 new weights and replays 3 fixed cases each.

## Scope and limitations

Register is learned only from the current narrow seven-work source collection. This experiment does not add transposition augmentation, instrument-dependent tessitura or broad repertoire. A preference for an observed source register can reduce useful transposition generalization. Held-out source accuracy, loop counts and register drift are separate outcomes; none alone certifies musicality. The reused two-work 21-prefix roster per seed remains a regression assay, not an untouched listening evaluation.

All checkpoints/optimizer states/RNG/protocols and raw outputs remain research artifacts. Existing Studio, its installed weights and decoding rules are unchanged. No installer or musicality certification is issued.

```bash
python scripts/train-observed-register-v104.py
python scripts/audit-observed-register-v104.py
python scripts/verify-observed-register-v104.py
python -m unittest discover -s training/tests
```

The training runner refuses to overwrite an existing archive directory.

## Results

Every row combines both seeds: 42 raw 96-attack continuations. Both variants share the same 1024 baseline.

| Updates | Input channel | ≥24 same-pitch cases | Pitch-pattern spans ≥24 attacks | MIDI-boundary cases | Mean held-out pitch accuracy |
|---|---|---:|---:|---:|---:|
| 1024 | zero | 2/42 | 22/42 | 11/42 | 23.31% |
| 1024 | register | 2/42 | 22/42 | 11/42 | 23.31% |
| 1280 | zero | 2/42 | 20/42 | 9/42 | 23.10% |
| 1280 | register | 2/42 | 19/42 | 9/42 | 23.10% |
| 1536 | zero | 2/42 | 16/42 | 15/42 | 23.46% |
| 1536 | register | 2/42 | 16/42 | 14/42 | 23.55% |

At the endpoint, both arms still have 2 long same-pitch and 16 persistent-cycle cases. The register input reduces boundary cases only from 15 to 14; this is not a stable resolution or evidence of musical quality. Its weights do learn nonzero values, but this small observed effect does not establish that more register training would help. The trial does not disprove all possible register-conditioned models. No weights are promoted.

421 training tests pass. The snapshot audit verifies 8 saved model/optimizer pairs, matched initial states/schedules, and that the zero-channel weights and moments remain exactly zero. Every initial trajectory matches its v103 parent. See the verification report for the 24 saved-weight raw replays and 7657 input/target checks.
