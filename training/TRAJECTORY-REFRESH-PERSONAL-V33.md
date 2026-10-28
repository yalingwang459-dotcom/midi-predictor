# Epoch-refreshed trajectory contrast v33

Personal research only. No desktop update, installer, runtime correction, or musical-quality claim.

Protocol recorded before results: continue each seed 42/43/44 from its v32 contrast-last checkpoint, with a new optimizer and a frozen reference equal to that checkpoint. Compare fixed and epoch-refreshed generated alternatives, both with contrast weight .2, beta .1 and source imitation .25. Keep the v32 source-based 768 TRAIN contexts (256/style), genuine repetitions, four-event-attribute joint log probabilities, 4 epochs x104 updates, balanced main batch96 and pair batch3, AdamW 1e-4 to2e-5, clipping1. All model parameters trainable; inference architecture unchanged. No generated quality threshold or test-case mining. Both arms begin with identical generated pairs; refreshed arm regenerates at the beginning of epochs2–4 under its current weights and recomputes frozen-reference scores on those new histories. Retain each refreshed cache. Teacher source paths and generated paths each use their own histories, with no source future exposed as input.

All seeds use identical main/pair RNG streams; refresh generation disables dropout and gradients. Selection uses original validation macro pitch NLL including unchanged epoch0. Preserve final weights independently. Compare source-match metrics and eight existing fixed 24-event raw greedy continuations for selected AND final weights. These repeatedly inspected test prompts are diagnostic, not fresh generalization evidence. Reject moved loops and alternating-pitch collapse as solutions. The source-preferred proxy is not human musical preference; prior audit did not prove staleness causes loops. A failed refresh experiment should close that hypothesis rather than justify more blind refresh training.

Training data: source-integrity-personal-v29, hash d95e36c63c1e65199db7669146653eeded6c4feeb4fcadcff440fe19cd196209. Existing source rights limitations remain; personal noncommercial scope only. No Mac inference certification.

Status: completed; no promotion. Scripts: scripts/train-trajectory-refresh.py and scripts/merge-trajectory-refresh.py.


## Completed results

All six runs completed416updates each,2,496updates total. All selected checkpoints are epoch4, identical to final weights in this experiment. Main-data hash and initial checkpoint hashes are recorded in the machine report. Every paired first epoch is numerically identical, and all regenerated positive states/labels equal the initial source paths. Each refresh changes673–697of768negative trajectories. The integrity report records cache hashes; this is not a musical-quality score.

| Arm | Macro test pitch match | Classical | Pop | Traditional | Known pop:428 touching runs, seeds42/43/44 |
|---|---:|---:|---:|---:|---|
| Fixed alternatives |29.7449%|23.7253%|26.3690%|39.1403%|2/1/8|
| Refreshed alternatives |29.7717%|23.9446%|26.3955%|38.9750%|4/1/8|

The refreshed arm improves only0.0269percentage points over matched fixed alternatives; no robust gain is established. Both are below v32 contrast selected29.915% and final29.906%, though v32 selection differs and is not the paired control here. Continued training is not automatically an improvement.

The loop problem remains: pop:256 generates23touching identical notes for seed42 in BOTH arms, and17for seed44 in BOTH arms. Refreshed seed43 improves quartet:8437280 from13to5but does not fix the broader behavior; refreshed seed42 worsens pop:428from2to4. Other regular interval patterns remain (e.g. seed44 quartet:8437280 repeated-three-interval-pattern rate19/21in both arms). All eight full timed generated event lists, selected and final, are retained. These are source-match and repetition diagnostics, not listening evidence or proof of classical compositional correctness.

Decision: refreshing alternatives each epoch is insufficient for this protocol. Do not continue increasing epochs under the assumption that stale negatives alone explain collapse. No output cap, heuristic decoder, desktop weights, or installer changed. Future work should test whether the corpus-preference objective distinguishes looping from coherent generated alternatives on TRAIN-selected contexts before another long optimization run; the present weak proxy is not a validated musical preference target.

Validation:248Python tests passed after restoring missing dependencies; new training and merge scripts compile and execute end-to-end. Additional integrity assertions verify all3seeds' first-epoch equality,9refreshed caches, unchanged source paths, identical source indices/data hashes. The fixed/refreshed generation difference is the intended intervention; compute overhead is greater in the refreshed arm, although update counts and initial parameter/sample/dropout streams match.

Reports: training/reports/trajectory-refresh-personal-v33-evaluation.json and training/reports/trajectory-refresh-personal-v33-integrity.json. Weights/caches remain ignored under training/runs/trajectory-refresh-personal-v33. Original v32 weights retained unchanged.
