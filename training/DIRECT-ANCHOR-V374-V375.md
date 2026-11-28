# v374–v375: direct next-note targets with complete source-view exposure

2026-11-28. Research only. No Studio/backend selector or installer update. The model architecture and native full128-pitch decoder are unchanged. No repetition cap, output repair, reroll, target substitution, source lookup or copied source continuation is added at inference.

## Question and grounded target

v372/v373 showed weak exact next-pitch fit on the admitted repeat-exit source positions despite modest improvement of a24-note source objective. That supplement averaged24 target losses, with only one term supervising the initial repeat anchor, and the400 draws covered173/171 initial source positions. v375 tests a direct first-target loss with complete source-view exposure, rather than assuming larger trajectory scores establish single-note learning.

Both seeds start from their same v367 preference weights, as in the previous controlled studies, rather than selecting a favorable v369/v372 outcome. Both arms retain the same72 main examples,18 sparse views, five current/future queries, original77 positive trajectory CE.1 and own-frozen-parent-relative preference.5. The added loss is ordinary next-pitch cross entropy on32 genuine source first targets: coefficient0 in control and1 in anchor. Both compute the extra forward pass. The extra target is the actual next note from its source, whether it continues a repeated pitch or exits it; there is no invented alternative note or blanket instruction to change after a fixed count.

The same377 TRAIN source positions provide1,458 authentic2/4/8/16-history views. They remain the existing five source groups, not new compositions; continuation examples still come from one Kopprasch collection. Existing source/edition credits and personal-research limits remain. Nothing is promoted from DEV, Rieding or Arban into training.

Each seed consumes12,800 initial-anchor views, grouped into400 batches of32. Uniform shuffled full-view epochs give **every view eight or nine exposures**, covering all377 positions. Sampling is not the prior half-continuation/half-exit, group-balanced recipe; the actual admitted view frequencies determine the mix. Same main/extra/future/old-pair/new-anchor draws, dropout seeds and observed-input token counts are matched within each seed. One persistent AdamW optimizer is used for each400-step arm, with no restart or outcome-based budget extension. Two arms×two seeds×400=1,600 new candidate updates; replay updates are counted separately.

All inputs are causal prior observations: last16 complete notes and observed progress of the provided history. Initial anchors contain no actual future note. The extra pitch target is the real first source successor, not a timing-vocabulary assumption; original duration/gap losses remain active. Extra and old trajectory forwards use evaluation mode with gradients; ordinary rehearsal retains training dropout identically in both arms. References explicitly use four CPU threads, native generation one thread, and updates four threads.

## v374: identify feasible source-fit checks before training

Identical model-input bytes can have different legitimate recorded successors. The read-only source audit groups exact pitch, interval, numeric timing/velocity, valid length and observed-progress features; its independent verifier rebuilds the groups using tuples rather than byte hashes. No grouping is deployed as a decoder.

| Observed length | Views | Distinct inputs | Conflicting input groups | Exact-label ceiling | Unambiguous views |
|---|---:|---:|---:|---:|---:|
|2|377|146|33|255/377|128|
|4|374|260|19|336/374|288|
|8|364|301|8|354/364|344|
|16|343|309|3|340/343|337|

A universal100% exact source-label claim on two observed notes would therefore be impossible for this input representation. This does not excuse indefinitely repeating a note, and an exact corpus successor is not the only musically valid possibility. Ambiguous inputs stay in training with their actual labels.

A new secondary TRAIN diagnostic gate was frozen in the v375 protocol before updates: among unambiguous L16 inputs, at least70% exact exit targets and90% real repeat continuations. There are271 exit and66 continuation views in these cohorts. These are feasible, source-defined learning checks, not a post-hoc way to qualify a model or a music-quality metric. Every old source/NLL/retention/F5/native gate remains required, including no ordinary new same24, all55 exact-prefix64 checks and AB8 nonregression. Reused regression primers are not a new blind listening test.

## Results: real target learning, still rejected

| Seed / arm | Unambiguous TRAIN exit | TRAIN continuation | Old DEV /1240 | Rieding /527 | Old DEV genuine /63 | Exact64 max same | Exact64 same24 cases | Exact64 AB8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|17 control|58/271|49/66|298|150|14|6|0|9|
|17 anchor|163/271|64/66|287|148|12|14|0|11|
|29 control|56/271|60/66|323|154|18|64|1|0|
|29 anchor|174/271|65/66|298|154|16|9|0|3|

The direct-target arms learn the admitted source task much better: exact exits163/271 (60.1%) and174/271 (64.2%) versus matched controls58/271 (21.4%) and56/271 (20.7%). Real continuations64/66 and65/66 also exceed controls49/66 and60/66. This is an actual supervised-learning effect on TRAIN, not proof of musicality or source generalization. Both exit results still miss the frozen70% learning gate.

Both anchor models avoid a24-note same-pitch run in this fixed55-primer64-note suite. However, their maximum runs remain14 and9, with11 and3 AB8 loops. Seed17's control already avoids same24 and has a smaller maximum run6, so the seed17 loop reduction cannot be attributed to the new loss alone. Seed29's control still produces64 same notes; anchor29 avoids that case but introduces AB8 loops. Both anchors also lose old DEV accuracy and reasonable-repeat retention versus control. Every candidate fails the frozen acceptance gates and none is selected for Studio.

The comparison within v375 isolates the extra loss under its complete-view sampling regime. Comparing to v372 also changes the extra coefficient, number/type of causal queries, corpus-view sampling and rehearsal draws; it cannot isolate a universal benefit of first-target loss versus trajectory loss by itself. A smaller same-note count cannot compensate for new two-note cycles or forgotten musical behavior.

These views include known exact feature overlaps with ordinary regression primers, including the two-C4 input, established in v372. Covering allviews here means those overlaps receive actual extra training. The suite is a known regression test, not a fresh unseen-context or blind listening test. The new TRAIN gate is defined within this admitted subset, not a proof that every label in the larger mixed corpus is jointly identifiable.

## Independent replay and preservation

All1,600 candidate updates are independently replayed in a separate process with every loss/token/RNG trace, final weights and optimizer tensors exact. Four complete initial/final/optimizer archives are retained. All1,458 extra causal anchors and actual source labels are independently checked, and all5,832 final source-fit queries are evaluated using a separate97-query batching/scalar-loss implementation. The verifier also saves initial parent source-fit measurements, rebuilds all full-view draws and proves all377 positions/every1,458view receive8–9 exposures per seed. Both input token and RNG traces match across arms.

It independently checks113,088 raw curve queries (max NLL delta3.05e-7) and2,640 scalar repeat decisions. It checks17,568 ordinary/F5 note pairs and regenerates1,056 selected pairs exactly, plus14,080 exact64 pairs with768 selected exact regenerations. Other final generated paths are structurally checked against recorded summaries rather than all regenerated a second time. All frozen gates, including the new unambiguous source-fit checks, and matched comparisons are rebuilt. No candidate qualifies.

## v376: source concentration, not a proven parsing defect

A read-only provenance audit checks every one of the377 supplemental source IDs and first labels against the original source positions. Of78 actual repetition-continuation positions,72 come from `kopprasch-40:span0` (25) and `kopprasch-40:span1` (47): the two source spans of the same named study40,92.3% of this supplemental continuation cohort. The other six positions come from studies43 (3),8 (2) and39 (1). This refines the earlier disclosure that all78 came from one Kopprasch collection.

These are position counts in this supplemental subset, not counts of independent pieces or the repetition distribution of the entire training corpus. The audit does not show a tie/parser defect, copying at inference or the sole cause of generated loops. Existing source contracts had already distinguished tie-free notation spans from performance-derived observations. No source label, sampler or model is changed after observing this audit.

The concentration makes source representativeness a concrete follow-up concern: retaining legitimate repetition must not let one repeated-note exercise define the default melody prior. A future data intervention should be prospective, diversify actual compositional source material and retain honest work/source splits and credits, while preserving correct repetitions rather than relabeling them. Adequate direct-target fit and robust closed-loop behavior are still required. The current source gains and fixed-suite absence of same24 do not establish musicality, blind cross-style ability, minimum-Mac latency or commercial clearance. Studio remains unchanged.
