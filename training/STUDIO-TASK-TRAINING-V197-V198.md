# MIDI task training v197–v198, 2026-11-19

Both controlled experiments failed the technical acceptance screen. No candidate is accepted as musically effective. Studio, installed model pins and installers are unchanged. Training activity, regression tests and lower loss do not establish musical quality.

## Data and controls

The v196 candidate was explicitly admitted for this experiment: eight training lines from five works, 6,049 positions, with a historically reused 119-position Grieg development line. Protected groups never expand the training vocabulary. This is existing audited public-domain material, not newly collected music or user uploads. It is neither a blind listening test nor evidence of cross-style generalization.

Queries use the same MIDI observation builder as the runtime service, including observed rectangle durations and beat positions. Short histories rebuild the runtime observation from the visible suffix; they do not slice hidden states containing earlier notes. No generated continuation receives an invented ground-truth label. Both seeds (17 and 29) are evaluated at the fixed final update, with no best-seed selection, runtime repeat caps, forced exits or pitch correction.

## Experiments

- v197: matched full-history and mixed-history training from the corresponding v191 parents, fresh AdamW, 128 updates per arm per seed (512 total). Each update uses 60 queries balanced across the five works. Mixed history includes genuine runtime suffixes of requested lengths 1, 2, 3, 4, 8, 16 and 32.
- v198: matched 48-unit and 128-unit GRUs from each v197 mixed-history final checkpoint, fresh matched optimizers, 64 updates per arm per seed (256 total). Parameter counts are 29,645 and 105,725. Growth preserves the old unit block and initial outputs; numerical probes and all initial sketch continuations match before training. This small pilot does not establish that larger models cannot help, or certify latency on a Mac.

The primary per-seed v197 gates were frozen before training: all 12 sketches must complete 24 acceptances; no eight-note identical or two-note alternating loops; no newly introduced four-identical, eight equal-interval or twelve same-direction sequences; short-context development pitch CE must not worsen; development pitch/duration/onset and source pitch/repeat/change accuracies must retain their specified tolerance. These sequence flags diagnose this task; they are not universal composition laws.

An additional conservative requirement rejects a no-op: resolve at least one failed control sketch or improve short-context pitch CE by at least 0.02. This tightening was implemented during v197, before examining its development/sketch outcomes; it was not part of the initial v197 frozen protocol. All v198 gates, including this requirement, were frozen before its training. No requirement was relaxed after results.

## Results

Each column aggregates both seeds: 24 sketch probes, each requesting 24 successive raw model predictions. Development accuracy averages the 3- and 4-note history queries; those are correlated measurements, not independent compositions.

| Measurement | v197 full | v197 mixed | v198 48 units | v198 128 units |
| --- | ---: | ---: | ---: | ---: |
| Completed sketches | 24/24 | 24/24 | 24/24 | 24/24 |
| Eight-note alternating loops | 2 | 2 | 2 | 3 |
| Four-identical sequences | 0 | 0 | 0 | 0 |
| Short-context pitch accuracy | 18.49% | 16.81% | 20.59% | 20.59% |
| Short-context pitch CE | 3.3227 | 3.1489 | 3.0796 | 3.0755 |

v197 seed 17 fails the alternating-loop gate; seed 29 fails pitch-accuracy retention. Both v198 seeds fail the alternating-loop gate and show no qualifying technical benefit over their matched controls. Source repeat prediction remains particularly weak (mean accuracy 2.17% for v197 mixed, 3.62% for v198 grown); suppressing all legitimate repeats would conceal rather than solve this weakness.

The absence of four identical notes on these reused synthetic sketches does not reproduce or cure the user's reported same-note incident. Alternating-note degeneration persists. These experiments provide no new evidence that accompaniment is improved: the separate pretrained multitrack model was not trained here.

## Preservation and verification

`reports/studio-training-v197-v198-verification.json` independently records checkpoint hashes, nonzero gradient norms and all optimizer step counters: 768 actual updates. The regression suite passed 695 tests; this verifies software behavior, not listening quality.

`research-archives/studio-capacity-v198/recoverable-v197-v198.tar.gz` preserves all eight final model/optimizer states, eight inference tensor exports, both original parents, exact protocols/vocabularies and a verified SHA256 manifest. It contains no corpus or user music. Intermediate checkpoints remain local. Per-run JSON and evaluation reports accompany the archive. Completed-run guards prevent an accidental rerun from being counted as new training.

Conclusion: preserve the negative results and checkpoints; do not distribute these candidates as an improvement or update Studio with them.
