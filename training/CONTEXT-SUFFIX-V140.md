# v140: authentic short context training, not musicality approval

Completed 2026-11-12. Installed Studio, backend routing and installers remain unchanged. Both seeds and all 0/256/512 checkpoints are retained. Two new 512-update trials (1024 updates total) start at the common v136 initial states; they are not continuation of a selected successful seed.

The v139 coverage audit found that the old 30-prefix regression roster contains at least 10 events per prefix, no single-note starts. Baseline training exposed only 119/123 single-event inputs in 65536 slots. This was insufficient coverage of the requested one-note interaction. It is a tested mismatch hypothesis, not proof of the sole cause.

Half of each original training cohort now retains its full observed context; half receives a genuine source suffix requested at lengths 1/2/4/8/16/32, capped by available history. Recompute adjacent intervals so the first visible attack cannot disclose a removed predecessor. Preserve actual known clock, last anchor, successor labels and source IDs. No fabricated/generated pitches receive a borrowed source future. Inference still sees the full available prefix. Architecture, optimizer and raw decoding are unchanged; no runtime repeat cap, forced leap, resampling, output repair or source retrieval.

Fixed final results, both seeds combined (flags may overlap):

| 96-attack assay | v136 full-context control | v140 suffix mixture |
|---|---:|---:|
| Single-note starts, cases | 30 | 30 |
| Same pitch for 24 attacks | 0 | 0 |
| Short pitch cycles | 28 | 0 |
| Directional / boundary flags | 0 / 0 | 0 / 0 |
| Existing real-prefix cases | 60 | 60 |
| Same pitch for 24 attacks | 3 | 5 |
| Short pitch cycles | 7 | 11 |
| Directional / boundary flags | 16 / 5 | 15 / 2 |

All final cases complete 96 attacks without unknown stops. Single-note starts are a synthetic diagnostic, not independent compositions or actual user project replays. Existing real-prefix regressions worsen. Purcell long-tail exact exits are 2/4 and legitimate repeats 2/2 for both seeds; four-head joint accuracy is 4/6 on those six TRAIN examples. Source fitting is not aesthetic validation.

Posthoc broader diagnostics test periods 1–32 with at least three repetitions and 24 covered elements; these are exploratory, not retroactively changed primary criteria. New cold outputs have no such persistent pitch/interval-rhythm cycles. Nevertheless **all 30 cold outputs use duration 1/2 and wait 0 for all 96 attacks, and all 95 internal pitch transitions are one or two semitones**. They remain scale-like and rhythmically flat. Wider warm-prefix pitch/interval-rhythm cycle counts worsen from 12/20 to 22/31 of 60. Absence of literal loops is insufficient.

Both fixed F5 auditions contain the initial F5 plus the first 32 raw predicted events, same piano SF2, 80 BPM, velocity 80, fixed synth gain 2.8, no accompaniment, reverb, chorus, per-clip normalization or humanization. MIDI, WAV, MP3, hashes and the earlier quiet rendering are archived. The user identified **“走向，节奏”** as needing improvement. This supplies no seed ranking, exact note labels or release approval. Feedback is preserved in `reports/context-suffix-v140-feedback.json`; music_quality_verified remains false.

Validation: 506 tests pass. Independent suffix/schedule reconstruction, all frozen tensors, 18 real-prefix cold96 + 6 native32 replays, 24 synthetic cold96 replays, and exact model/optimizer/RNG replay of both 256→512 halves (512 replayed updates) pass. Reports and full optimizer archives preserve every milestone. Linux verification does not certify a full Mac request under 500 ms.

Next research gate: improve learned phrase contour and rhythm while retaining short-context coverage and testing long-prefix regressions. First audit source phrase/rhythm balance and previous failed joint/future objectives; predeclare a matched test before further optimization. Do not derive invented gold notes from qualitative feedback, impose leap/rhythm quotas, or equate extra training steps with success. No v141 training has been run.
