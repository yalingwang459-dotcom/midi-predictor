# v108–v109: exact-source transition replay and learned pitch–duration dependence

## Source transition audit (v108)

Before another architecture change, follow each source target to the next row in the same work and annotated source line. Replaying the original intervening events and target reconstructs every next observed token prefix exactly: 19015 transitions across 19073 rows. This verifies original row adjacency and target placement without changing any sample.

The generation codec, even given the true next target, sums intervening silence and emits one rest. There are 26 next-prefix token differences (24 new TRAIN, 2 validation), from merged silence tokens or rest/skip/multirest distinctions. There are also 8 differences in next-attack phase or meter (3 old TRAIN, 2 new TRAIN, 3 validation), including two unpredicted meter changes. These categories can overlap. None occurs exactly at an initial regression-roster target. This does not rule out downstream influence or prove a universal cause of degeneration. It also does not justify presenting a large target-index bug as discovered. Rest representation and future meter/placement changes remain explicit limitations; they are not silently repaired in v109.

This is a source audit, not another model-training result. The full mismatches, source IDs, original silence tokens and replay states are saved in `reports/source-state-replay-v108.json`.

## Paired event-distribution trial (v109)

The original model independently chooses next pitch and next written duration. The trial tests a learned conditional relation between them. It does not assume every independent combination is wrong or that joint prediction alone ensures good music.

Both arms use exactly the same trained v106 expanded checkpoints (seeds 17/29, fixed 512 endpoint); v107 readout weights were rejected and are not promoted into the next backbone. The same core/AdamW moments and counters are restored independently. Each arm adds trainable pitch factors 255x8, duration factors 12x8, and a 48-to-8 context gate, for **32203 parameters** in both models. Factors are identically initialized per seed with normal std1; gate weight/bias start at zero. Both initially reproduce parent source predictions and all 21 raw 96-attack trajectories exactly.

Let `g(h)` be the context gate, `U[p]` pitch factors and `V[d]` duration factors. Both joint-logit tables include the original pitch and duration logits:

- Separable control adds `(U[p] + V[d]) dot g(h) / sqrt(16)`. It remains a sum of pitch-only and duration-only logits; the conditional joint distribution factorizes. All factor and gate parameters are trainable and used.
- Coupled model adds `(U[p] * V[d]) dot g(h) / sqrt(8)`. It can learn context-dependent pitch–duration relationships.

The two normalizations match initial expected component variance under the stated factor initialization. Both models have the same active parameter shapes and zero initial interaction. The architectures still differ in parameterization and optimization; no exclusive causal claim beyond this matched package is made.

Both train the **same** pitch–duration joint negative log likelihood plus 0.3 role CE and 0.3 wait CE. At zero gate this is pitch CE **plus duration CE with weight 1**, unlike the parent's duration weight 0.3. This objective change applies to both arms and is reported explicitly; improvement over the unmodified parent cannot be attributed solely to coupling. No target duration is an inference input: the network computes a table of possible next pitch/duration pairs solely from observed past context, then directly chooses the maximum-logit pair. This is a native joint classifier, not a score applied by an external reranker or a correction to an accepted note. Role and wait remain independently predicted.

The next source event's pitch/duration is a training label, not a known future condition at prediction. No repeat cap, pitch-specific ban, forced turn, artist routing, source-memory retrieval, output sampling or candidate retry is added. Only original physical MIDI bounds mask pitch rows. UNKNOWN duration/wait classes remain explicit codec stops rather than being removed to improve a success count.

The same exact 128 row batches contain 64 old and 64 new TRAIN examples. Source schedules reconstruct v106 and verify the first 512 updates by SHA256, then continue 512 updates per arm (2048 new updates total). All fixed 512/768/1024 core-update milestones and both seeds are preserved, without best checkpoint or favorable example selection. The source corpus, clock/register features, split grouping and raw 96-attack regression roster remain unchanged. The roster has been repeatedly reused and is not a fresh generalization or listening test.

Tests verify initial event-MAP/likelihood equivalence, exact separability of a trained control parameterization, representable dependence in the coupled table, physical pitch masking and padded-input exclusion. The audit reloads all 8 new weights/optimizer archives, checks restored-core and fresh-factor step counters, verifies both fixed source schedules, and replays 3 raw cases per saved checkpoint. Source accuracy and structural outcomes are reported separately, not as musicality scores. No Mac latency is certified.

```bash
python scripts/audit-source-state-replay-v108.py
python scripts/train-joint-event-v109.py
python scripts/train-joint-event-v109.py --verify
python -m unittest discover -s training/tests
```

Completed archives are not overwritten. All source licensing/provenance and personal-research scope remain unchanged. No installed Studio, production model routing, weights or installer is changed.

## Results

Each row combines two seeds and 42 raw 96-attack regression trajectories. The 512 baseline is shared and reproduces the v106 parent.

| Core updates | Distribution | Long same-pitch cases | Persistent pitch cycles | MIDI-boundary cases | Mean source pitch accuracy | Mean pitch-duration accuracy |
|---|---|---:|---:|---:|---:|---:|
| 512 | separable | 2/42 | 10/42 | 15/42 | 25.52% | 18.35% |
| 512 | coupled | 2/42 | 10/42 | 15/42 | 25.52% | 18.35% |
| 768 | separable | 4/42 | 14/42 | 14/42 | 25.22% | 17.57% |
| 768 | coupled | 4/42 | 13/42 | 14/42 | 25.37% | 18.23% |
| 1024 | separable | 2/42 | 17/42 | 14/42 | 24.99% | 17.84% |
| 1024 | coupled | 2/42 | 19/42 | 16/42 | 24.57% | 17.45% |

The fixed endpoint shows no improvement from coupling: both models still have 2 long same-pitch cases; coupled persistent cycles are 19 versus control 17, and boundary cases 16 versus 14. Pitch and pitch-duration source-match accuracy also decrease slightly in both seeds. All trajectories complete without UNKNOWN-timing stops. Neither branch meets the repetition/register requirements, and no weights are promoted.

The audit records conditional pitch-duration mutual information on the fixed first 128 validation contexts as a mechanism check, not a musicality score. Separable values are numerically zero (about -5e-8 nats). Coupled means are 0.00630 and 0.00979 nats for seeds 17 and 29: the branch learns nonzero dependence, but that does not improve these generation outcomes. All predeclared intermediate results remain preserved.

433 unit tests pass. All 8 new checkpoint/optimizer archives, exact restored-core/fresh-factor counters and independently reconstructed schedules pass verification. 24 saved-weight raw trajectory replays match exactly. Source transition audit, weights, optimizer/RNG, protocols and all raw outputs are retained. No installed Studio or installer changes.
