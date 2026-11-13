# v173: actual matched optimizer experiment, rejected

This is an isolated fresh-model Op.50TRAIN-only fit/feedback sandbox, NOT cross-work validation. All851positions belong to one work; the conservative Op40/Op50family is excluded from heldout claims. No train/test cut is made inside that work. Candidate headers/provenance are pinned Public Domain declarations retained in v161; literal local alias scanning in v167does not establish historical semantic/all-edition clearance. No other trained weights or data are loaded. Global admission/production splits remain unchanged.

Before optimization, a protocol froze two seeds17/29, two arms,256updates each,64source IDs per batch, AdamWlr.001/defaultbetas/weightdecay, gradientnormclip1, five-head objective and reused-context feedback metrics. Same31input/48hidden architecture, same initial tensors per seed, same targets and shuffled source-ID schedules. Written control uses64written events, local written logduration, observed clocks and one zero column. Timeline uses64attacks, log1pobserved onset interval+validity and clocks. This is a representation PACKAGE comparison: context contents/extent/features and generation adapters differ; not a single-feature ablation. Identical initialization does not imply identical step0logits for different inputs.

Four actual256update runs=1,024NEWoptimizer updates. Saved128/256model/AdamW/RNG states support resumption; completed invocation performs0newupdates. Independent128→256replay in all four runs matches512optimizer updates and final tensor/optimizer states bit exactly. All40raw96feedback cases replay exactly. Initial source-fit metrics are recomputed from independently restored shared initial tensors. Checkpoints and raw histories retained; no seed selection.

| Outcome across both seeds | Written control | Attack timeline |
|---|---:|---:|
| Feedback probes complete96attacks |20/20|20/20|
| Contains24same-pitch attacks |0/20|0/20|
| Contains8attack alternating-two-pitch cycle |20/20|19/20|
| First detected cycle interval1semitone |19cases|19cases|
| Generated→generated overlaps |63|480|
| Generated→generated silence-head disagreements |98|559|
| Mean same-source TRAIN pitch accuracy |36.02%|31.67%|
| Mean same-source TRAIN onset accuracy |62.02%|43.56%|

Control's remaining cycle is2semitones. These metrics detect specified failures, not listener-rated musicality. All cases complete, so zero same24does not hide early stops, but pervasive alternating semitone loops are unacceptable. The new representation is rejected for promotion: it lowers source fitting and creates many more timing conflicts. It does NOT solve repetition or musicality. Single-work training cannot establish cross-style performance; increasing repertoire or epochs is not justified as a cure by this experiment alone.

Timing diagnostic aggregation was harmonized after inspecting the raw adapters: only generated→generated transitions count in BOTH arms, excluding the first source→generated transition. Original raw decisions, optimizer schedules, checkpoints and trained outputs were not changed. A separate40case feedback-only replay verifies these harmonized counts, without repeating optimizer steps. The earlier512update replay establishes final optimizer identity; raw-output replays remain exact.

625unittest tests pass. Results: `reports/timeline-comparison-v173*.json`; checkpoints/per-arm curves/raw histories/logs in `research-archives/timeline-comparison-v173/`. No installer/Studio/current trained-backend update, background job or listening/latency approval. Next research should diagnose what source-supported duration/articulation information is needed in a causal common representation; this failed package is not a new baseline to promote.
