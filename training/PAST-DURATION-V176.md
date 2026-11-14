# v176: causally observed past-duration comparison

2026-11-14. Same isolated Op.50TRAIN-only sandbox as v173/v175, no cross-work or production admission. Two seeds17/29restore the corresponding timeline512parent, model/AdamW/RNG intact. BOTHarms expand GRU31→33input with identical zero new weights and zero new AdamW moments. All labels,851source IDs, loss weights, shuffled-pass continuation schedule, clipping and256update budget512→768are matched. Control sees zero new columns; treatment sees past log1pduration and a known-value bit. This directly tests the new input at matched parameters/initial state, not against a different old written-context architecture.

`past_duration_timeline.py` computes each attacked note's total only from available written heads and outgoing ties. Unresolved visible tie chains remain unknown. The LAST/CURRENT attack duration is always masked in both training and generation, even when a caller knows it, so unseen future ties cannot enter current inputs. Past completed source chains canonicalize to the same duration as a flat written note. Generated duration is stored as known but becomes a visible feature only when that attack becomes past. Unknown initial seed durations stay unknown after generating a successor; no source continuation is consulted to fill them. This missing-information pattern is explicitly represented, not claimed equivalent to later receiving real source continuation observations.

Independent source audit physically truncates all851exported-event prefixes and checks every input tensor against the corresponding full-source prefix projection. Current-duration channels are zero in all cases. Four unit tests cover future current-tie length independence, completed-tie/flat equivalence, generated current-to-past visibility and persistent unknown seeds.

Four×256=1,024NEWoptimizer updates. Saved640/768model/AdamW/RNG checkpoints retained. Four640→768replays match512optimizer updates exactly, including final optimizer state; all40raw feedback histories and their summaries replay exactly. Both expanded initial states and optimizer moments match per seed.629unittest tests pass. Completed experiment invocation does0newupdates.

| Result across seeds | Zero-channel control | Past duration/mask |
|---|---:|---:|
| Same-source TRAIN pitch accuracy |55.29%|55.52%|
| Real repeats retained/12, seeds17/29 |6/3|6/3|
| Positive silence-head detections/23 |0/0|0/0|
| Raw feedback cases complete96 |18/20|18/20|
| Invalid raw pitch stops |2/20|2/20|
| Contains24same-pitch attacks |0/20|0/20|
| Contains8attack alternating-two-pitch cycle |16/20|17/20|
| Generated→generated overlaps |81|77|
| Silence/onset-head disagreements |168|143|

Two early stops in EACHarm are failures, not evidence of solved loops; denominators retain all20cases. The treatment does not improve two-pitch cycles, legitimate repeats or missing silence. Small fit/timing-count differences do not establish musicality improvement. NO_PROMOTION; no trained/backend/Studio replacement or installer change.

To rule out an unused connection, final control new-column weights are exactly zero; both treatment weight norms are nonzero. At fixed trained treatment weights, zeroing the new inputs changes pitch argmax at37/16of851same-TRAINpositions. The feature is active, but this input ablation is not a heldout benefit estimate or a distinct retraining comparison. A harmless scalar-conversion warning in the first audit was corrected by detaching before norm extraction; no weights/data/experiment changed, both logs retained.

Artifacts: `reports/past-duration-v176*.json`, complete checkpoints/raw decisions/logs in `research-archives/past-duration-v176/`. No future labels assigned to generated histories, no hard repeat cap, resampling or pitch/rhythm repair. Remaining work is to diagnose longer-context/self-feedback failures and broaden rigorously separated source evaluation; neither blind extra epochs nor this added feature alone has solved the user's goal. No latency certification or background training job.
