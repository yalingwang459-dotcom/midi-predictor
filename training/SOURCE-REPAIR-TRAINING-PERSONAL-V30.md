# Source integrity training comparison v30

Personal research only. No installer or desktop replacement.

## Fixed before training

The TRAIN-only beat annotation audit verifies all 80 POP source hashes and checks beat column values/periodicity. Actual beat files contain two binary marker columns; the README's description of beat order does not unambiguously establish their meter/downbeat/pickup semantics. Do not rewrite the 61 1/4 headers on that basis. Both training arms retain the original POP inputs. This step cannot claim to have recovered correct pop meter.

Compare original v16 TRAIN data against v29 conservative folk-source repair, leaving both validation and test files byte-identical. All 80 folk works remain, but ambiguous bars and quantized overlapping contexts are excluded, changing context coverage and the 128-target subsample. This comparison measures the combined repair policy, not each component independently. Legacy holdout metric annotations remain imperfect.

Three seeds 42/43/44. Same v25 best attention checkpoint for each pair, full parameter training, no new heads. Eight epochs x104 updates, batch96 (32 per repertoire), same sampling and dropout RNG seed, AdamW1e-4 linearly to2e-5, weight decay .01, clip1. Objective pitch CE+.25 each gap/duration/velocity CE. Select original validation macro pitchNLL, including unchanged epoch0. Report all seeds, original heldout test exact-match metrics, selected/final weights, known pop:428 and the eight fixed raw24-note timed rollouts. No output corrections, repetition limits, sampling, or F5-specific training.

Different TRAIN row pools necessarily yield different sampled examples; matching RNG and update count does not mean identical examples. Source quarantine shortens folk contexts, so success is not assumed. Exact match and repetition diagnostics do not certify listening quality or Mac latency.

## Completed results

All three original-data control runs exactly reproduce v27 control validation NLL trajectories and selected test macro pitch accuracy (zero difference). Thus the comparison has a reproducible matched baseline.

| Arm | Selected epochs, seeds42/43/44 | Macro pitch match | Classical | Pop | Traditional | Known pop:428 maximum touching repeated-pitch run in 24 generated events |
|---|---|---:|---:|---:|---:|---|
| Original TRAIN | 7/8/8 | 29.797% | 23.479% | 26.834% | 39.078% | 13/4/3 |
| Source-repaired TRAIN | 7/6/6 | 29.791% | 23.602% | 26.940% | 38.830% | 3/5/3 |

Overall delta is -0.006 percentage points; per-seed paired deltas are -0.0127/-0.1623/+0.1567 percentage points. There is no overall exact-match improvement. Unselected final-checkpoint means are29.807% original and29.767% repaired. Neither selected arm reaches the older v20 reference34.208%.

The known pop:428 prompt improves for seed42, worsens for seed43, and is unchanged for seed44. This is not a general loop fix. The fixed eight-work audit still contains 24 identical touching generated notes on Mozart K333-3 (repaired seed42), 23 on pop:256 (seed42), 19 on quartet:8437280(seed43), and14 on folk:47(seed43). Some formerly shorter runs worsen: K333-3 seed43 goes5→11 and seed44 goes10→21. Low repeated-pitch counts also coexist with repeated interval patterns; they are not a musicality pass.

Decision: retain the source-integrity fixes and their provenance as data preparation, but do not promote these weights, change decoding rules, replace the desktop model, or issue an installer. Conservative data quarantine alone does not resolve free-running melodic collapse under this training protocol. The effects of less context, changed sampling positions and corrected annotations are combined here; no single causal attribution is established.

Reports: `training/reports/pop-beat-annotations-v30.json`, `training/reports/source-repair-personal-v30-evaluation.json`. All 80 TRAIN POP beat files have strictly increasing timestamp rows and binary marker columns. Original MIDI/beat file hashes and README/workbook fingerprints are recorded. An attempted independent public GitHub issue lookup was blocked by the execution proxy (HTTP403); no undocumented interpretation from online discussions was used. POP meter alignment remains unverified.

Training/evaluation/annotation scripts compile successfully. Data hashes, unchanged holdout bytes and baseline reproducibility were checked in the actual runs. This step changes no production predictor code; prior source-integrity unit tests remain applicable. No listening, Mac latency or musical-quality certification is claimed.
