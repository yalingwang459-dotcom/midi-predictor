# v379–v381: exact state recurrence and authentic context-length exposure

2026-11-28. No Studio/backend/installer update or inference correction. Every prediction remains one raw next note; repeated acceptance is evaluated for64 notes. Current detailed history remains16 notes plus the existing same-pitch progress summary.

v379 reconstructs actual model input tensors for all55 saved greedy trajectories of both v378 diverse parents. Identical input includes pitch, interval, timing/velocity, valid length and observed-progress features. A repeated state must also have the same saved complete next-note output. Selected repeated queries are independently recomputed and produce exactly equal logits. Parent17 has23 cases with an exact state recurrence and parent29 has33. Periods include2/4/5 as well as22/32/36; these totals must not be described as all two-note loops. A long musical theme can repeat within a finite excerpt, while the deterministic model cannot distinguish a later visit to an identical state. This is not proof that every periodic fragment is aesthetically bad or that one change guarantees a cure.

The v380 hypothesis is limited: sparse supplemental2/4/8/16 histories may leave natural intermediate query lengths poorly trained. Both arms start from the same v378 diverse weights, retain architecture/objectives/source mixture and receive400 updates per seed. Each32-target batch contains exactly the same source positions and actual next pitches in both arms. Control retains sparse requested lengths; dense draws uniformly from1 through each source's available real input length, at most16. No history is invented and target notes never enter their own inputs. Ambiguous cropped contexts remain legitimate probability-learning examples, not a unique-successor oracle. These are supplemental repeat-prefix examples; this is not a newly collected generic singleton corpus.

Both arms have identical main/extra/future/old-pair draws and dropout RNG. Observed token counts and encoder work intentionally differ. Dense reaches every length1–16, not every source-position/length combination. Existing work selection and source splits stay intact; acceptance remains pinned to v367 plus the old unambiguous source-fit gates and strict greedy same8/AB8 zero checks. No model-memory extension or new parameter is introduced here. Exact-state recurrence is a descriptive audit, not a post-hoc gate replacing the registered criteria.

## Results: rejected

| Seed / arm | TRAIN exact exit | TRAIN continuation | Old DEV /1240 | Rieding /527 | DEV genuine /63 | Exact64 max same | AB8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|17 control|197/271|64/66|295|144|16|6|1|
|17 dense|188/271|64/66|285|145|13|6|5|
|29 control|200/271|65/66|325|144|19|9|2|
|29 dense|192/271|65/66|328|143|14|5|1|

Dense's maximum same-note runs are6/5 versus control6/9, but AB8 worsens1→5 in seed17 and improves2→1 in29. Old DEV also moves295→285 and325→328; genuine-repeat retention falls in both seeds. All candidates fail the frozen gates. There is no consistent musicality/retention win and none is selected for Studio.

The post-training v381 audit uses the same input-state procedure on all four final models, preferring a short-period example for selected numerical recomputation when available:

| Model | Cases with exact input recurrence /55 | Cases with period<=8 |
|---|---:|---:|
|17 control|45|1|
|17 dense|36|5|
|29 control|48|23|
|29 dense|33|14|

Covering intermediate history lengths does not eliminate deterministic cycles. It can change which transitions are learned and prevent some cycle entries, but provides no extra information once the model again sees an identical state. This motivates a separate, prospective memory-window experiment; it does not prove a longer window is sufficient, nor that data or decoding choices are irrelevant.

## Independent verification

All1,600 candidate updates are independently replayed exactly, including every loss/token/RNG trace, final weights and optimizer states. Four complete initial/final/optimizer archives are retained. The verifier proves matching source IDs and targets per slot and authentic lengths, reconstructs every draw, checks every source context and independently evaluates the common old/new source-fit cohorts using97-query batches. The full augmented input bank is larger than the sparse source-fit cohorts: source-context and source-fit query counts remain distinct in the receipt.

It checks113,088 raw curve queries,2,640 scalar repeat decisions,17,568 ordinary/F5 note pairs (1,056 selected regenerations) and14,080 exact64 pairs (768 selected regenerations). Other final generated paths are checked structurally rather than all independently regenerated. Known primer/source overlaps remain disclosed; there is no fresh blind/listening, cross-style, minimum-Mac or commercial acceptance.
