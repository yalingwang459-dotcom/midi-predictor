# v290 diagnostic repeat-exit linear probes

2026-11-25. Frozen Notochord, no Studio/backend/generation changes. Classifier training is NOT next-note model training.

Question: do frozen features permit a simple linear distinction between genuine repeated-note continuation and exit? Use all411repeat rows from v286,286train/125development validation with prior group partition unchanged. Class1=exit, class0=continue. Arms: observed-past-only h_proj(h).tanh; prior gold-time/velocity-conditioned features (future-information comparison, not deployable); scalar preceding run length; past-only features with shuffled training labels. Seeds17/29, train-only feature normalization, class-balanced BCE, fullbatch AdamWlr0.01/weight_decay0.01,256steps, fixed0.5threshold and final step, no tuning. All8classifier fits repeated from initialization for exact optimizer replay.2,048new classifier updates plus2,048verification-only updates, ZERO Notochord optimizer updates.

Observed features feed events strictly BEFORE target_event_index; neither target pitch nor target timing/velocity is available to the past-only arm. Conditional features intentionally include gold timing/velocity, so any superiority is not usable proof of causal next-note performance. Majority and shuffled-label/run-length comparators contextualize a small selected dataset. Validation is repeatedly examined vocal development data, not independent final holdout; Lakh overlap unknown. Short/near-duplicate and source rights limits persist.

Report preserves protocol rowIDs and hashes, all probabilities/losses/linear coefficients, aggregate and per-group metrics. Train normalization statistics can be reconstructed from hashed external feature caches; feature caches themselves are NOT Git-backed. All linear probe fits are verification artifacts, never used to steer, reroll or cap output pitches. Good classification would not establish exact next-pitch choice or native musical improvement; weak classification would not prove the representation contains no useful information.

Results and next decision follow after execution.

## Result and disposition

Past-only balanced accuracy60.16%/64.14% across fixed seeds; training98.55%both, indicating a large generalization gap. Validation exit recalls80.65%/82.26% but continue recalls39.68%/46.03%. AUC~.667/.669. Run-length balanced accuracy49.60%; shuffled-label past-only49.59%/50.19%. Gold-conditioned60.96%/64.14%, without a consistent large advantage in this small experiment.

Descriptively, past-only representations support some linear discrimination on this repeatedly examined development split, but not reliable repeat/exit decisions. These are point estimates, not statistical significance or cross-style evidence. Training-group correlation, small validation groups and unknown corpus overlap limit interpretation. Do not claim missing representation is ruled out; a linear probe cannot establish model capacity or optimal objective. Do not use this classifier to force exits: it rejects most legitimate continuations at its fixed threshold and cannot choose the correct new pitch.

All8fits replay deterministically,2,048classifier updates verified separately. Independent verification reconstructs logits from saved coefficients/train-only normalizers and checks reported recalls, balanced accuracy, split separation and row alignment. Notochord weights and generation outputs remain unchanged; no raw music-quality trial was run in this stage.

Next research question is whether an observed-context training objective can improve BOTH kinds on disjoint work development without the current generalization gap. Freeze a next-note objective and genuine-repeat retention criterion before training; retain independent raw same/alternating tests. No extra threshold search on this validation split, no inference gate, no claim of a solved repetition problem.
