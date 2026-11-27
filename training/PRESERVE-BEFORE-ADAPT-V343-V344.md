# v343–v344: retain before adaptation, rejected

2026-11-27. No Studio/backend-selection/installer change. This is a matched learning experiment, not a qualified musical model.

Unlike v342 recovery after forgetting, both arms start from v329 relative teachers whose old development repeat-continuation recall is 63/63 and 62/63. Canonical v338 widening preserves the pitch function within 3e-5, and v340 timing vocabulary expansion is measured in the shared initial baseline. Full initial states are archived and independently regenerated across processes. These teachers were never musically qualified: high repeat recall alone is inadequate.

Two seeds × control/preserve × 1,152 steps = 4,608 actual candidate updates. Each seed shares initialization, expanded v340 batches, fresh AdamW at 1e-4 and complete-note loss. Preserve adds coefficient-one TRAIN-only KL to the same 13,803 old-vocal non-exit length-4/8/16 anchors as v342; control adds zero. All 19,783 previously admitted solo positions are visited once/twice per run. No new works, DEV anchors, synthetic F5 labels, inference teacher, pitch cap, reroll or repair.

## Results

| Arm | Old DEV correct /1240 | Genuine repetition /63 | Exact exit pitch /62 | Old TRAIN exit /173 | Rieding DEV /527 |
|---|---:|---:|---:|---:|---:|
| Control 17 |355|36|7|49|103|
| Preserve 17 |384|58|2|40|91|
| Control 29 |354|54|2|55|118|
| Preserve 29 |370|59|1|47|114|

All four fail qualification gates, including old TRAIN exit accuracy below 70%. Preserve is better at recalling legitimate repetitions than its matched control but worse at exiting them. This is not evidence of musical improvement.

The descriptive v344 audit was frozen after v343 training began, before this candidate-cohort audit; it is not a replacement preregistered acceptance gate. For old DEV, positive means source successor repeats the last pitch after an existing run; negative means it changes. A changed but wrong pitch counts as a binary exit, not musical success.

| Model | Repeat TP /63 | Wrongly repeats FP /62 | Changes TN /62 | Balanced accuracy |
|---|---:|---:|---:|---:|
| Initial 17 |63|62|0|50.00%|
| Initial 29 |62|59|3|51.63%|
| Control 17 |36|40|22|46.31%|
| Preserve 17 |58|55|7|51.68%|
| Control 29 |54|52|10|50.92%|
| Preserve 29 |59|57|5|50.86%|

Thus preservation also carries the teacher's erroneous continuation preference. This identifies a limitation of this teacher/objective combination, not a universal architectural cause. Repeat recall 58/63 or 59/63 must never be presented alone as success.

Native primary+short tests, generated Same8 / alternating8 totals: control17 sampled3/0 greedy0/2; preserve17 sampled3/0 greedy1/4; control29 sampled4/0 greedy4/0; preserve29 sampled1/0 greedy3/0. Ordinary cases still fail, and prefix-visible repetitions are audited separately. In unlabelled F5 stress, every arm has a greedy case with 48 visible repeated notes: **24 supplied +24 newly generated**, not 48 newly generated. F5 is an observed behavior test, not invented ground-truth training data.

## Reproducibility and limits

The verification receipt records all 4,608 training updates independently replayed with exact loss/KL/anchor counts, final weights, optimizer and RNG; four full initial/final/optimizer archives checked. Initial/final native and F5 traces contain 26,352 note pairs structurally and visibly checked, with 1,440 selected pairs independently regenerated exactly; remaining pairs were not regenerated. v344 independently recomputes all binary source decisions with a different batch size and scalar confusion accounting. Reports and archive hashes are machine readable under `reports/` and `research-archives/preserve-before-adapt-v343/`. Intermediate training snapshots remain external; this is not a complete workspace backup.

Existing repeated DEV is research feedback, not fresh validation. Expanded material retains its original BY-SA/public-domain declarations and source contracts, not commercial clearance. No listening approval or minimum-Mac latency certification. Old run-count v255 and persistent-memory v180 failures remain relevant; neither is an untried guaranteed fix. Next investigation must distinguish correct teacher knowledge from incorrect repeat bias and verify exit learning alongside continuation, before another model promotion.
