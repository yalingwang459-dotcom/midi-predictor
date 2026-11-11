# v133: freeze the original core while learning prefix memory

Two new512update runs completed(1024new optimizer updates). Compare against both immutable v131 history joint-training controls, not four new runs. **Same24falls4→3/60and cycles14→9, but directional24worsens38→43. The remaining three long-repeat failures and directional drift prevent promotion. Studio remains unchanged.**

## Hypothesis and frozen comparison

v132found that learned GRU components support established repeated/stepwise modes on actual joint-model contexts, while the memory branch supplies most genuine Purcell exit gains. This does not prove the core initiated those failures: the first generated notes entering eventual same-pitch windows often differ from the core's mode. Freeze original pitch/role embeddings, GRU and original four heads while training the same causal-history residual. This tests learning allocation/coadaptation, not a guaranteed fix or removal of known bad outputs.

Earlier v15tested a frozen-base parallel-GRU residual on a different personal-distillation task/data package without validated capacity benefit. The current intervention is not a new universal idea. It is a controlled v131-specific comparison with exactly the same initial tensors and source stream.

Both original v106parents, seeds17/29, identical v131zero-head initialization, same64event architecture and raw argmax/physical MIDI mask. All23774source-row initial logits match the archived initial model per seed. Total210688parameters unchanged;180768memory parameters learn,29920original parameters remain bitwise fixed. **Trainable capacity/optimizer parameter membership intentionally differ from the210688trainable joint control**; do not describe this as equal trainable capacity. No dropout or batch statistics make train/eval freezing ambiguous in this architecture.

Both receive exactly the same65536source exposures as their cached v131controls:32old+32horn+32complete+16old141repeat-tail+16Purcell per128batch,512updates, full shuffled passes with carried tails and identical seeds. Same TRAIN-only timing vocabulary, original pitch CE+.3other head CE, fresh AdamW lr.001 decay.01 clip1, now on memory parameters only. Every batch checks the frozen parameters have no gradients; all archived points check exact original tensors. No new data/label, generated-state target, gate, forced turn, repeat cap, resampling, output reranking, retrieval or source repair.

## Fixed checkpoints, including negative outcomes

| Seed/update | Exact genuine exits /4 | Genuine repeats /2 | Joint long source /6 | Same24 /30 | Cycles /30 | Directional24 /30 | Bounds /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|17/256|2|2|4|2|7|20|15|
|17/512|4|2|6|0|1|21|9|
|29/256|0|2|2|5|7|25|21|
|29/512|4|2|6|3|8|22|20|

Both final models still learn all4exact TRAINexit pitches and retain2genuine repeats, including all four event attributes(6/6joint). These remain six witnesses from one Purcell piece, not six independent works or musicality/generalization approval.

Matched fixed512totals(cached joint→frozen):

| Measure /60 | Joint | Frozen |
| --- | ---: | ---: |
|Same24|4|3|
|Cycles|14|9|
|Directional24|38|43|
|Physical MIDI bound cases|37|29|
|Full96|60|60|
|Unknown timing stops|0|0|

Same24pairing resolves2old failures, retains2and introduces1newfailure. Cycling resolves11but introduces6; direction resolves5but introduces10; bounds resolve15but introduce7. A favorable seed17does not authorize selecting its weights: seed29still has3same24cases and worsens cycles6→8. All0/256/512checkpoints, full optimizer/RNGstates and negative outcomes are retained. Native weights remain about0.83MiB; unchanged architecture does not turn the earlier Linux tensor-only timing into a user-Mac/full-request latency test.

## Source retention

Final pitch accuracy, joint→frozen:

| Seed | Other old TRAIN | Horn TRAIN | Complete TRAIN | Purcell TRAIN | Old validation | Reused reserved source |
| --- | --- | --- | --- | --- | --- | --- |
|17|51.98→52.13%|42.40→41.74%|39.38→34.41%|92.26→92.86%|22.95→24.39%|29.84→27.50%|
|29|50.92→50.71%|41.88→39.75%|37.61→33.13%|91.67→88.10%|23.31→24.99%|28.70→29.79%|

Keeping original tensors fixed does not guarantee preserving the whole network's previous predictions: the trained branch still changes joint logits. Several TRAINcohorts lose fit relative to joint training; reused validation improves but fresh generalization is not certified. Neither source accuracy nor a lower repeat count proves a good melody.

## Verification and next gate

Five existing structural prefix-memory tests pass. Verification checks all six checkpoint files, semantic metadata, optimizer counters/parameter membership, frozen tensors, source hashes and every scheduled exposure against cached controls. Source subset decisions at each milestone, all final source metrics, old-validation/reused-source metrics and summary counters are recomputed. Cold96/32replays check the original full event decoder. Both256→512optimization halves are replayed with exact final model/optimizer/RNGstate equality; this is512replayed updates, not replay of all1024new updates. Both exact half-replays pass;18cold96and6native32replays pass. Final optimizer/RNGstate equality and all stated source/checkpoint checks pass in the verification JSON.

No promotion, installer, production route, background work or source reservation changes. BoismortierOp40remains unused. Freezing alone does not solve the problem. Before another capacity/allocation variation, inspect the remaining3frozen same24cases and worsened directional cases against source-fed conditional behavior and prefix differences, preserving entire histories, real timing and all seeds. Do not simply continue the favorable seed, relabel generated histories with unrelated source successors, or add a runtime correction. No further training is implied after this report.
