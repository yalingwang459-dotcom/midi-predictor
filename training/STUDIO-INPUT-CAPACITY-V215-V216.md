# Actual-input ambiguity audit and matched relative GRU capacity trial

2026-11-20. Research only; no Studio update or musical-quality acceptance.

## v215: what the actual input can distinguish

6049 old TRAIN targets, eight lines from five works. Hash the actual float32 model input, including visible-current masking and sequence shape; do not hash work IDs or future labels. The observed relative-input within-pool majority ceiling at history lengths 1/4/8/16 is 29.44/92.84/98.35/99.37%. Six-decimal signature normalization independently leaves those ceilings unchanged. Current relative models reach only about 34% training accuracy at length4 or longer.

This does not identify faulty labels: identical short histories can legitimately have different continuations. The empirical lookup ceiling is neither population accuracy nor musical quality. Relative representation loses absolute-register distinctions, especially at length1; no target relabeling or majority decoder was applied.

## v216: bounded replication, not a new promised remedy

Two fixed seeds, matched 48 versus192 hidden-unit GRUs, current relative MIDI representation. Both warm-start from v203 relative final parents with the same TRAIN-expanded timing vocab as v206. Gate-wise growth copies the old units and initially disconnects extra units from old states and outputs. Tests verify preserved initial logits, actual cache/batch agreement and nonzero new-column event gradients. All12 initial frozen rollouts match.

Each run has1024 AdamW updates, batch60, lr0.001, gradient clipping1. Same work-balanced source IDs, labels and suffix RNG in each paired run; no new loss, note repair, repeat cap or decoding change. Old6049positions optimized; Sitt3998 transfer only; Arban reserved with zero model queries. This revisits failed v198 capacity experiments with the current relative representation and a longer budget. Source-fit gains alone cannot qualify it.

| Seed | Hidden | TRAIN next-pitch accuracy | Dev length4 accuracy | Dev length4 CE | AB8 cases /12 | Direction12 cases /12 |
|---|---:|---:|---:|---:|---:|---:|
|17|48|36.90%|11.76%|3.1996|0|0|
|17|192|53.51%|16.81%|3.4088|1|4|
|29|48|35.53%|16.81%|3.0981|0|2|
|29|192|51.69%|15.13%|3.1102|0|6|

All four runs completed. Neither large-model seed passes the fixed combined retention/continuation screen against matched final small models, initial parents or v206 ordinary controls. The larger model learns more source next-note labels but worsens frozen rollouts and validation CE. This rejects capacity alone as an effective update under this protocol; it does not establish that capacity never matters. Grieg development and the12 sketches have been reused repeatedly and are not blind or broad-style proof. No independent listening or minimum-spec Mac timing certification.

Verification restores all four final model/optimizer states from the5.5MiB recovery archive, checks hashes and1024-step counters, replays sample RNG, reproduces full TRAIN/development scores and all frozen rollouts. The48-unit runs at512updates reproduce v206 control model tensors exactly. The archive includes both parents and the pretraining protocol; intermediate checkpoints remain local. Actual total4096updates, not a claim of effective improvement.

Next research requirement: stop treating a higher teacher-forced source-fit score as success. Any next candidate must improve fixed raw multi-accept rollouts, preserve next-event timing and pitch validation, and be evaluated on genuinely separated additional melodic works before listening or installation. Preserve existing failures as regression examples; do not rewrite labels or force away legitimate repeated notes.
