# v371–v372: actual repeat exits and continuations as sequence supervision

2026-11-27. Research only. No Studio/backend selector or installer update. No inference rule or output cap is introduced.

## Grounded data intervention

The v370 independent coverage audit found six repeat-prefix exits and zero repeat-prefix continuations among the existing77 trajectory queries, with just one repeated-prefix query at input length2. This describes those trajectory query beginnings, not all ordinary rehearsal or repeated notes inside their positive futures. It motivates a separate data intervention from v369's negative refreshing. v372 uses the same v367 preference parents as v369; no v369 outcome selects a new parent or seed.

v371 takes **all** existing TRAIN positions that have at least two equal final observed pitches and a verified24-note actual continuation. It admits both actual next-note exits and actual next-note continuations, without filtering the subsequent real24-note path for repetition or any other pattern. No negative is created and no arbitrary different pitch becomes a training target. The criterion is generic; no C4 regression pitch or test primer selects a source position.

The derived subset contains377 positions:299 exits and78 continuations, with1,458 authentic2/4/8/16-history views. Exits span the existing five groups; all78 continuations come from the Kopprasch collection. These remain the same existing source works and editions, not377 new pieces or new cross-style coverage. All data were already TRAIN, so no DEV, Rieding or Arban position moves into training. Source/edition credits and personal-research restrictions remain; there is no commercial clearance claim.

The separate v371 verifier checks every input/identity/credit field, retains exactly all377 eligible source IDs and proves all9,048 real future links against original source positions in the same group and source line. The preparation and verification receipts' `no_model_has_consumed` fields record the pretraining state at their creation; v372 subsequently consumes this verified subset.

## Fixed controlled trial

Two arms×two seeds×400 updates=1,600 new candidate updates, with400 fixed in advance. Both arms start from identical v367 preference weights and retain the72+18+5 source/future losses, original77-path positive pitch CE.1 and own-frozen-parent-relative preference.5. Fixed parent references use four CPU threads explicitly. Each arm uses one persistent optimizer; intermediate checkpoints, initial/final states and optimizer histories are saved.

Both also compute24 causal pitch queries from a real repeat-prefix trajectory per step. The only intended treatment difference is the extra pitch CE coefficient:0 in control and.1 in coverage. Source views, main/extra/future/old-pair draws, dropout seeds and input token counts match within each seed. The additional path forward is computed in both arms; its zero coefficient in control prevents its labels from updating that control.

The sampler alternates genuine repeat continuation and exit,200 each per400 updates. The200 exit views cycle the five available source groups equally (40 each), with shuffled queues within group. Continue views are shuffled from the single available continuation collection. Available authentic history lengths are sampled through those view queues; there is no artificial extension of short source histories, pitch relabeling, source copying at inference or test-specific training.

Each extra24-note trajectory is teacher-forced causally: a target becomes observed input only for later predictions. Inputs use the last16 complete observed notes plus progress from the full provided branch history. Actual durations/gaps/velocities remain past context; only pitch is scored in this extra loss, avoiding output-vocabulary assumptions about timings. Original timing heads still receive their ordinary supervision. Trajectory forwards use evaluation mode with gradients; ordinary source loss forwards retain training dropout.

The inherited gate covers source accuracy/NLL and genuine-repeat retention, TRAIN exit>=70%/continuation>=90%, F5 same8=0, no ordinary new same24, no new same24 across all55 exact-prefix64 continuations, and no AB8 regression. Reused DEV/primer tests are regression evidence, not a fresh blind test. Even a local gate pass would still require listening, broader source diversity, minimum-Mac latency and licensing review before release.

## Results: rejected

| Seed / arm | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Exact exit /62 | Exact64 max new same | Exact64 same24 cases | Exact64 AB8 | Extra-source CE, last100 matched draws |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|17 control|284|146|12|9|64|1|4|2.5929|
|17 coverage|294|146|12|11|64|2|0|2.2004|
|29 control|314|144|18|6|64|1|0|2.4627|
|29 coverage|312|143|18|6|64|2|38|2.0630|

Every model still adds64 C4 notes after the exact two-C4 prefix (0.375seconds each, velocity80, zero gaps). All four fail frozen source/native gates. Extra real-source coverage lowers its own TRAIN CE slightly on the matched final100 views, but is not a loop cure. Seed17 loses its four AB8 cases but has an additional same24 case; seed29 increases AB8 from0 to38/55 and same24 cases from1 to2. This is a substantial regression, not a qualified tradeoff. Neither candidate is selected for Studio.

The fixed same-parent/control setup does not support a claim that refreshed negatives or the particular class-balanced real-source supplement, at these weights/budgets, solves the problem. Sparse coverage was a measurable gap, not a proven sole cause. Positive source paths and real repeat continuations remain valuable evidence, but more training of these existing five groups must not be presented as broad musical knowledge. Any follow-up needs further source/phrase coverage and a prospectively justified model/objective question, not another inference-time repetition patch or a claim that a smaller TRAIN loss means musicality.

## v373: does the extra source target itself fit?

This read-only audit scores the first next pitch on all1,458 authentic views of the377 admitted TRAIN positions for both parents and all four v372 final models. It uses separate batch128 evaluation with48 scalar query checks; the separate verifier checks all8,748 stored source targets/predictions and independently rebuilds every aggregate. It is a TRAIN diagnostic, not an additional optimization run or music/generalization acceptance.

| Model | L2 true exit, exact pitch | L2 true continuation | L16 true exit, exact pitch | L16 true continuation |
|---|---:|---:|---:|---:|
|parent-17|37/299|73/78|50/276|56/67|
|parent-29|44/299|75/78|51/276|60/67|
|control-17|44/299|75/78|54/276|56/67|
|coverage-17|45/299|75/78|58/276|62/67|
|control-29|34/299|75/78|49/276|60/67|
|coverage-29|37/299|75/78|54/276|65/67|

The supplemental objective modestly improves some source fit, but exact exit-note accuracy remains low even at16 observed notes:58/276 and54/276, versus controls54/276 and49/276. Correctly continuing a repetition is much easier here, reaching62/67 and65/67. This does not mean every exit error is a same-note error; the audit separately records predictions equal to the last pitch, and many wrong exits are different but incorrect pitches.

The377 positions define the admitted dataset, not a guarantee that every position/history view was drawn in400 updates. The verifier records sampled unique source positions and lengths per seed. The new loss also averages24 target pitches, so its initial repeat-exit/continuation anchor receives one24th of the extra.1 loss weight. The first-target fit table does not imply that all these source views received identical exposure or that their target is uniquely musically valid. Ordinary source supervision had already consumed these source positions before v371; the new intervention adds sequence/view coverage, not new compositions.

Before proposing additional future heads or claiming a corpus-learning cure, a follow-up should establish direct next-note learning and adequate exposure on these admitted repeat-exit/continuation cohorts, while retaining genuine repetition. Input ambiguity and feasible fit ceilings must be checked before setting a near-perfect fit target. Any such capacity/coverage improvement must still pass held-out source and closed-loop tests; memorizing these source positions is not sufficient for release.

## Independent replay, exposure and regression overlap

All1,600 v372 updates are independently replayed exactly in a separate process: every loss/token/RNG trace, final weight tensor and persistent optimizer state for all four initial/final/optimizer archives. The verifier independently checks34,992 unique causal extra-path contexts against actual prior notes and source targets. Each seed draws200 continuation and200 exit views,40 exits from each of five groups, but the direct initial-anchor draws cover173/171 unique source positions rather than all377. Later teacher-forced path notes can supply additional targets, so these counts concern initial-anchor exposure.

The initial-input feature audit finds exact overlaps between the supplemental bank and two ordinary regression primers. `short2-input9-stream17` (the two-C4 case) matches80 initial views:28 source exits and52 actual continuations. `short2-input13-stream17` matches13:11 exits and2 continuations. Feature equality includes pitch, intervals, numeric duration/gap/velocity, valid length and observed progress; it is more than matching pitch names. No overlap is used to alter source selection or the frozen sampler after training.

Among actually drawn initial-anchor views, seed17 draws30 C4-matching continuation views and no C4-matching exit view; seed29 draws34 continuation and4 exit views. The other primer has one sampled exit in17 and one sampled continuation in29. Thus the C4 regression cannot be called a fresh unseen-context generalization test after this intervention, and the actual extra initial-anchor exposure is asymmetric. It remains a valid known-loop regression, which both candidates still fail. Natural source collisions and competing real next-note labels also mean the first2-note input has no unique universal correct musical successor. This does not excuse continuing64 identical notes or prove that this sampler imbalance alone caused the failure.

The verifier independently checks113,088 raw curve queries (max NLL delta2.76e-7) and2,640 scalar repeat decisions. It checks17,568 ordinary/F5 pairs and regenerates1,056 selected pairs exactly, plus14,080 exact64 pairs with768 selected exact regenerations. Other final paths are structurally checked rather than all regenerated again. All gates and matched comparisons are rebuilt. The read-only v373 audit separately checks8,748 source-target predictions with48 scalar model checks and independently recounted summaries.

Across v369 and v372 this turn:3,200 new candidate updates and3,200 exact replay updates, eight complete initial/final/optimizer archives, all eight candidates rejected. No Studio/backend/installer is updated, and no listening, blind cross-style, minimum-Mac latency or commercial acceptance is claimed.
