# Completed repeat audit and native-context target test

v47is a read-only post-hoc diagnostic on reused v46validation, no optimizer updates. All180raw pitch traces reproduce v46stored results. On1898real context1inputs, actual next-note repeat frequency is23.8672%. Expanded v46models assign mean repeat probability31.29–32.67%, but repeat is the highest-ranked pitch75.24–76.13%ofthe time. These are distinct measures. In10full24same-pitch trajectories,158of230internal repeat transitions have repeat probability below.5: a pitch can remain top1because alternatives are individually less likely. This shows that high-confidence repetition is not the only observed mechanism. It does not prove a complete causal decomposition, full calibration, or a preference for sampling as the product fix.

v48completed all768updates: six paired128step final checkpoints, no selection/sweep. Only actual stored context buckets1/2-4/5-16/17-64 were stratified; no long history was cropped and assigned an invented next-note target. Each treatment batch quarter covered each bucket, with source labels unchanged and natural repeats retained. Source styles and old/new allocation matched control. All279unit tests pass.

| Three-seed mean unless stated | Continued replay control | Actual-context coverage |
|---|---:|---:|
| Top1repeats on one-note inputs | 77.2216% | 74.5346% |
| Mean predicted repeat probability | 32.2645% | 31.0822% |
| One-note-context source pitch match | 22.1988% | 22.8662% |
| One-note-context source pitchNLL | 2.49892 | 2.49659 |
| All-new-validation macro-style pitchNLL | 1.94556 | 1.94666 |
| Full24same cases/30prompts,seed42 | 3 | 4 |
| Full24same cases/30prompts,seed43 | 4 | 5 |
| Full24same cases/30prompts,seed44 | 3 | 3 |

Treatment reduces native-context repeat top1rate relative to each matched control, but the warm v46mean was already75.5883%: the absolute change from warm start is only about1.05percentage points. Full24same loops do not improve and increase in two paired seeds. Same30source-frozen prompts are reused, not90independent works; full musicality requires separate listening, and this target test does not qualify for product promotion. Tiny source match/NLLchanges should not be presented as the requested loop solution. Budget128is limited and cannot establish that every native-context training approach must fail.

Final checkpointSHA/seed/arm/128updates/common within-pair warm start and immutable pretraining protocol hash are verified in summarize-native-context.py. Treatment sample counts are exactly1536in each old/new context bucket,12288source examples/arm. New TESTremains sealed. No inference cap/reranker/repeat penalty, Studio update, installer, or background training. Weights remain under ignored runs/native-context-v48; reports/code retained.

Research decision: this specific small source-coverage adjustment is insufficient. Further work should test decisions under self-fed histories and longer musical structure, with a training target that does not falsely assign the original source future to a divergent generated history. More source likelihood alone cannot be reported as musical preference. Reusing the same validation to sweep loss weights or calling a decoder patch new learning is not justified. No next method has been implemented or certified by this result.
