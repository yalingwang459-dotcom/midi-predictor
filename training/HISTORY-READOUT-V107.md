# v107: a trained-GRU history readout, with a last-state residual control

The v106 expanded-corpus endpoints still contain long same-pitch runs, persistent cycles and register drift. This step tests a readout package rather than prescribing turns, repetition limits or a next-note rule. The original GRU already processes the observed past; its final state is not merely the last note. The intervention asks whether direct access to its earlier states helps beyond that compressed final state.

Both v106 expanded seeds, 17 and 29, are used at their fixed 512-update endpoints. The core's complete weights and AdamW moments/counters are restored independently. Both models add the same zero-initialized 48x48 linear residual projection and a 48-element zero query. Total capacity is 32075 parameters, versus 29675 in the parent. Both initially reproduce the parent's held-out metrics and all 21 raw 96-attack trajectories exactly.

- `last`: `h_last + projection(h_last)`. The query is a zero-gradient dummy, remains part of the matched parameter/optimizer group, and has no prediction effect.
- `history`: `h_last + projection(weighted_sum(h_i))`. Scores are query dot hidden-state / sqrt(48), masked to the actual observed sequence length, then normalized over valid positions. The zero query starts as a uniform readout. Only already-observed forward-GRU states are accessible.

The two arms have identical tensor counts and a trainable projection. History additionally uses 48 effective query degrees of freedom; this is a package comparison, not exclusive causal proof about attention independent of all capacity or optimization differences. Unlike the rejected fresh attention replacement in v101, the trained recurrent backbone is preserved at initialization.

Data, timing vocabulary, observed register/clock, loss, clipping and decoder remain unchanged. Source-family split groups are unchanged. Each exact-size batch has the same 64 old and 64 verified new training rows in both arms. The v106 schedule is reconstructed and its first 512 updates SHA256 checked before continuing. Each arm receives 512 new updates; all fixed cumulative 512/768/1024 milestones and both seeds are retained. Four arms perform 2048 new updates. Core optimizer counters continue from 512; added readout/query counters begin at zero. No dropout or stochastic output sampling is used.

The source context contains at most 64 observed notation events (including silence and graces), not future targets or source continuation lookup. Tests check initial parent-logit equality, padded-position exclusion, uniform valid-state pooling and unchanged predictions under altered padding. The expected uniform mean is checked with floating-point tolerance rather than bitwise equality, since averaging with normalized float32 weights can differ slightly in summation order.

Generation still predicts one next attack, uses raw argmax and only the original physical MIDI0–127 bound mask. No repeat ceiling, forced melodic reversal, preferred key, source-memory retrieval, candidate reranking or output correction is added. All three original source-role, duration and wait heads remain part of the same next-attack training objective; dynamics/phrase/harmony labels are not invented.

The audit reloads all eight new model/optimizer snapshots, checks hashes and counters, verifies matched initial states and source schedules, and replays three fixed raw cases from each saved weight. Every predeclared trajectory is retained and diagnosed. The same two-work regression roster has been reused through research; it is not an untouched generalization or aesthetic test. Counts of cycles and boundary visits are descriptive and cannot establish music quality. No Mac latency is certified.

```bash
python scripts/train-history-readout-v107.py
python scripts/train-history-readout-v107.py --verify
python -m unittest discover -s training/tests
```

The runner refuses to overwrite completed archives. No installed Studio, production weights, routing or installer is changed. Source edition/provenance and personal-research rights remain those recorded in v105–v106.

## Results

Each row combines both seeds and 42 raw 96-attack regression cases. The 512 baseline is shared and is the parent model before added updates.

| Cumulative core updates | Readout | ≥24 same-pitch cases | Persistent pitch cycles | MIDI-boundary cases | Mean held-out next-pitch accuracy |
|---|---|---:|---:|---:|---:|
| 512 | last | 2/42 | 10/42 | 15/42 | 25.52% |
| 512 | history | 2/42 | 10/42 | 15/42 | 25.52% |
| 768 | last | 4/42 | 16/42 | 9/42 | 25.58% |
| 768 | history | 5/42 | 20/42 | 11/42 | 25.64% |
| 1024 | last | 2/42 | 16/42 | 16/42 | 25.13% |
| 1024 | history | 1/42 | 10/42 | 22/42 | 25.73% |

At the fixed endpoint, history readout reduces same-pitch cases from 2 to 1 and persistent cycles from 16 to 10 versus the matched last-state residual. However, MIDI-boundary cases increase from 16 to 22. Relative to the unchanged parent (2 same, 10 cycles, 15 boundary cases), cycles are unchanged and boundary drift worsens. Mean source next-pitch accuracy is slightly higher, but this does not compensate for generation failures. This is not an overall improvement or a repetition/musicality solution; no weights are promoted. All predeclared intermediate outputs remain in the report.

429 unit tests pass. All 8 new model/optimizer snapshots pass hash, identity, optimizer-step and independently reconstructed sampling-schedule checks. 24 saved-weight raw trajectory replays match exactly. Both parent baselines reproduce all original predictions. Query/projection norms are recorded in the verification report; the last-state dummy query remains exactly zero. Studio is unchanged, and no installer is issued.
