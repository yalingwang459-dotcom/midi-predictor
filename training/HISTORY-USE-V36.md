# Validation suffix-history audit v36

After v35 failure, audit whether its selected absolute-margin models use history beyond the last few notes. All3seeds; unchanged checkpoints; validation only, no test prompt selection or new training. Compare legitimate most-recent1/4/16/64note contexts on identical source targets; assert target tensors and last pitches match across conditions. Preserve observed meter/phase and use the existing feature API. Measure source pitch accuracy/NLL, same argmax as full context, KL divergence, repeat-last prediction rates including cases where the source changes pitch. Provide full validation and a matched context>=32subset, plus per-style summaries so short contexts cannot hide the intervention.

Shortening history resets first interval/gap and changes ordinal positional embeddings. These are normal suffix-context inputs, but multiple input changes prevent interpreting the result as a uniquely isolated causal estimate of long-range musical structure. Same argmax alone does not mean distributions are equal; include KL. A difference from full context does not establish musicality, and source-match does not measure quality. Do not use these ablations as runtime corrections or choose a seed/history length for deployment from them.

Status: completed. No Studio update, installer or commercial-clearance claim.


## Results

Matched context>=32subset:993validation rows from25works, identical across seeds/lengths. Mean of3seed accuracies for1/4/16/64notes:19.235/27.325/29.842/29.876%; pitchNLL2.772/2.398/2.328/2.309. Argmax agrees with full context23.196/56.260/67.774/100%. Thus the model is sensitive to more than the last note and distributions still change beyond16notes, but full64does not materially improve argmax source match over16in this subset. This is not proof of good learned phrase structure.

On the same matched long-source subset, supplying only1last note predicts a repetition59.483%on average; full context9.936%. These are truncation interventions on late source targets, not native melody-beginning evidence. Separately, native1-context validation contains152rows from30works; source next pitch repeats in12.5%, while current model top1repeat fractions are57.237/56.579/53.289%, source accuracy16.447/17.763/16.447%. Argmax frequency is not probability calibration; a repeated pitch can be the mode even if aggregate observed repetition is low. A single pitch also underdetermines key/style/phrase. Do not equate exact-source mismatch with bad music or enforce a target repetition frequency at inference.

Coverage audit: TRAIN native1-context rows total1,412/21,384(6.60%), classical314/5760,pop872/10116,traditional226/5508. Hence short contexts exist; the audit does not prove insufficient coverage causes loops. It motivates a matched source-supervised suffix-augmentation experiment rather than a repeat-output penalty. No future labels are invented, and the upcoming experiment must also retain long-context accuracy and raw-rollout diagnostics.

Reports: training/reports/history-use-v36.json and training/reports/history-length-coverage-v36.json. Dataset manifest/hash and selected checkpoint hashes verified, target and last-pitch equality asserted across all four input conditions. Script executes successfully. No parameters changed in this audit.
