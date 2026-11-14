# v179 causal persistent-query proof / v180 matched memory trial

2026-11-14. Same isolated Op.50TRAIN-only sandbox (851queries/one work), no new/global source admission or heldout/cross-style quality claim. No Studio/backend/installer changes.

## Causal current/past semantics

`persistent_attack_memory.py` preserves a completed-past GRU state plus the current attack feature. Query i reads completed state only BEFORE i; current duration channels are zero. A full-source sequence tensor can contain later completed durations, but unidirectional states at<i and the masked current query cannot read them. Training computes shared completed-past states and parallel masked-current queries for selected source IDs; no original successor is assigned to a generated history.

In inference, cache stores hidden-before-current and the current feature. When a new observed/generated attack arrives, previous current is reprocessed as past, then the new current is queried with duration hidden. A previously unknown duration may be updated ONLY by an actual newly available observation. Unknown seed tie ends remain unknown during generation; no source continuation fills them. Current generated duration is its own prediction, not a future gold value.

Two-parent preflight checks13actual prefixes per seed before training. Full v179proof checks851physically truncated source prefixes PERseed: native recomputation, all-source causal queries and incremental cache agree within2e-6. Mutating future pitches/current+future durations leaves query unchanged; future/current-duration gradients are zero, non-vacuous past gradients are nonzero. Four unit tests exercise these properties. They establish implementation causality, not musical quality.

## Matched optimizer comparison

Bothseeds17/29resume corresponding v178window128-1024parent model/AdamW/RNG. Same33input/48hiddenGRU weights/parameter counts, source query-ID schedules, labels, loss weights, clipping and256updates1024→1280. Window control resets a128attack context; persistent arm queries all causal completed past and carries state across generated attacks. Same update/query budget is NOTsame FLOP/token/wall-time budget. Four×256=1,024NEWoptimizer updates;1152/1280model/AdamW/RNG snapshots retained.

| Outcome across bothseeds |128window|Persistent cache|
|---|---:|---:|
| Same-source TRAIN pitch accuracy |74.74%|74.32%|
| Alternating-two-pitch cycle8by96 |14/20|12/20|
| Alternating-two-pitch cycle8by160 |18/20|16/20|
| Complete160attacks |14/20|16/20|
| Invalid raw pitch stops |6/20|4/20|
| Same24by160 |0/20|0/20|
| Generated→generated overlaps |102/2832=3.60%|120/2870=4.18%|
| Silence/onset-head conflicts |194/2832=6.85%|244/2870=8.50%|

All raw failures and all20cases per arm remain in denominators; no selected-seed promotion. Modest loop/completion changes do not establish musicality and timing conflict rates are higher. Decision NO_PROMOTION. Same-source repeats: EACHarm/seed has10TP,4FP,2FN(12true repeat positions);83.3%recall is not perfect repeat handling. Positive silence-head detections are7/23and9/23with0FPon815known ordinary cases, in BOTHarms. These are TRAIN-only counts, separate from onset-implied gaps, not a generalization certificate.

## Cache audit

All2,894persistent raw decisions replay.75generated-prefix checks compare the cache against full recomputation on its OWNhistory (no source gold targets), matching within2e-6. No exact persistent-cache state recurrence is detected in these160step probes, yet16/20behavioral two-note loops persist. Thus changing stored state is not equivalent to learning to escape musical loops, and no exact repetition within160does not rule out effective forgetting, near-limit cycles or later convergence.

Audit sees81cached tensor elements:48hidden-state values+33current-feature values, with no retained autograd graph under inference no_grad. This is cache tensors ONLY, not total model/process memory or a minimum-MacBook latency certification. Initial seed processing still scales with its length. The scalar observation count is not fed into the model as a fake phrase-position label.

641unittest tests pass. Independent1152→1280replays match512optimizer updates and final optimizer/model states bit-exact; all40raw160step outputs replay exactly, initial model tensors match per seed. Completed invocation performs0newupdates. Reports `persistent-memory-v179*.json`, `persistent-memory-v180*.json`; code/protocols/full checkpoints/raw histories/logs retained under corresponding research archives. No pitch cap, resampling, loop ban or output/rhythm repair.

Next decisions must address learned trajectory/rare-transition behavior with independent repertoire evaluation; neither fixed-window expansion nor this persistent-state change alone has met the user's musicality goal. No background training job or promoted model.
