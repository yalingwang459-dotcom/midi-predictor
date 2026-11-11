# v135: same-cohort source-contour replay

Two new512update runs(1024new optimizer updates) completed. Cached v133frozen-core controls remain immutable. **True source turns improve, but same24worsens3→6/60and cycles9→13. Reject as a combined repetition/musicality fix; no promotion or Studio update.**

## Controlled learning change

Same original v106parents via exact v131common initialization, seeds17/29, frozen original29920parameters,180768trainable causal-memory parameters,210688total parameters. All23774source-row initial logits match the archived initial model. Same four output heads, source-only TRAINtiming vocabulary, AdamW lr.001 decay.01 clip1, pitch CE+.3other head CE, raw argmax with physical MIDI support. No branch/feature/decoder change.

At each original128batch, keep first24of the old/horn/complete32streams plus all16old141repeat-tail and all16Purcell positions:104identical exposure slots. Replace the remaining8per ordinary cohort with full shuffled traversals of that SAMEcohort's observed>=8step-interval positions. Criterion was already used for TRAINdiagnostics inv123; no generated pitch, target-category quota or heldout successor selects the pool. Counts13old+232horn+17complete=262; actual176continued steps,82reversals,1repeat,3larger same-direction intervals all remain. Targeted8streams use seeds+500000/+600000/+700000; original streams retain their original seeds and carried tails.

Total batch size128, total65536exposures/model, old/horn/complete/Purcell cohort doses and exact original repeat/Purcell streams stay fixed. Per-work/position exposures deliberately change. Both cached control full-stream hashes and new104common-slot hashes are recorded. Replaying24/128=18.75%of positions is a declared treatment, not an optimal dose established by this experiment. No new music, synthetic labels, wrong-context future targets, runtime rule, forced turn, repeat ceiling, source retrieval, output switching/reranking or resampling.

## Source learning: better turns and continued steps, but incomplete retention

Fixed512 TRAINsource predictions:

| Seed | Actual reversals recognized /82: control→replay | Exact reversal pitches /82 | Actual continued-step direction retained /176 | Exact continued-step pitches /176 |
| --- | --- | --- | --- | --- |
|17|14→51|7→44|161→173|149→167|
|29|9→40|5→34|144→173|129→165|

This is not merely always reversing: recognition of genuine continued steps also improves. Exact262pool pitch accuracy rises59.54→80.53%and51.15→75.95%. Still, both models miss the pool's one real repeated target and three larger-interval targets. Category recognition is not exact pitch, and source fit is not musicality/generalization.

Both finals still match all4Purcell source exit pitches. Seed17now incorrectly changes one of the2genuine continued-repeat targets(delta0→2atrecord23708); seed29retains2/2. Seed17therefore falls6/6→5/6joint long-source accuracy despite the entire Purcell exposure stream being unchanged. Preserving sample exposure alone did not preserve that prediction. This is evidence of the observed tradeoff, not proof of one optimizer-gradient cause.

## All nonzero milestones

| Seed/update | Exact Purcell exits /4 | Genuine continued repeats /2 | Same24 /30 | Cycles /30 | Directional24 /30 | Bounds /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|17/256|3|2|4|10|12|6|
|17/512|4|1|3|7|12|3|
|29/256|1|2|6|6|22|13|
|29/512|4|2|3|6|22|14|

All0/256/512weights, full optimizer/RNGstates and negative outcomes are retained. No early point or favorable seed is selected.

Fixed512control→replay totals over60raw96prefix cases: same243→6, cycles9→13, directional2443→34, physical-bound cases29→17; full9660→60, unknown timing stops0→0. Same24pairing resolves1old failure, retains2and introduces4newones. Direction resolves13, retains30and introduces4; cycles resolve7, retain2and introduce11; bounds resolve17, retain12and introduce5. These counts concern reused regression prefixes, not independent pieces or aesthetic scores. Fewer directional flags and bound hits do not compensate for worsened long repetition.

## Ordinary source retention

Final pitch accuracy, cached frozen control→contour replay:

| Seed | Other old TRAIN | Horn TRAIN | Complete TRAIN | Purcell TRAIN | Old validation | Reused reserved source |
| --- | --- | --- | --- | --- | --- | --- |
|17|52.13→50.83%|41.74→40.47%|34.41→34.61%|92.86→91.67%|24.39→22.18%|27.50→27.97%|
|29|50.71→49.75%|39.75→39.72%|33.13→33.97%|88.10→90.48%|24.99→25.46%|29.79→28.70%|

## Verification and limits

16existing tests covering motion categories, complete-input aliases, prefix-memory structure, carried fixed-size batches and causal context reconstruction pass. Every new batch checks that the frozen core has no gradients; every archived point retains its exact initial core tensors. Verification recomputes source pool membership from observed TRAINevents, all checkpoint/counter/hash metadata, treatment/control/common schedules, actual-source subset outputs, all final cohort metrics, reused validation metrics and raw summaries. Cold original-decoder replays and exact256→512model/optimizer/RNGhalf-replays cover both seeds. All checks pass:18cold96and6native32replays; both exact half-replays reproduce final model/optimizer/RNGstates. These half-replays total512updates, not all1024new updates.

Inference is unchanged: same bounded64events/210688parameters and about0.83MiBweights. Earlier Linux warm tensor-only timings remain limited; no new user-Mac/full-request500msclaim or whole-process memory measurement. No new reserved work queried; BoismortierOp40and all prior rights/quarantines remain.

## Next gate

Do not extend this replay dose or promote the apparent register improvement. The model learns more real TRAINturns and continued steps but still trades them against valid repeats and free-run stability. Review existing representation/clock trials(v103–104andv122), then examine how current model-visible pitch/register and actual rhythm histories distinguish retained versus broken true-source contexts before another architectural or objective change. Do not declare missing exact TRAINmatches the sole cause, transfer a source successor to a generated state, combine favorable outputs across models, or claim that a hand correction has trained the musical relationship. No further run or background training is implied after this report.
