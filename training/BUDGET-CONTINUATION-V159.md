# v159 — actual optimizer/checkpoint continuation from256to512

2026-11-13 (Asia/Shanghai). Four resumed models: wide256and octave12, seeds17/29. Each adds256updates from its actual v157/v158source-interiors checkpoint256:1024newoptimizer updates total. No reset to a fresh model or fresh optimizer, no new data, representation, loss, learning rate or decoder. This is a new predeclared budget-curve experiment; earlier fixed256update reports remain immutable. Allfour parents are continued, not a selected favorable seed.

## Continuation and recovery

Restore original model, AdamW moments/step256, and Torch RNG. Reconstruct each source/suffix stream from its original seed and continue carried tails; original prefix256digest must match the parent, and snapshot384/512digests are retained. Source/encoder hashes and parent report/weight/resume hashes bind the protocol. Core parameters remain frozen. Original source-interior row-normalized loss and true labels stay unchanged. Source TRAINgroups remain disjoint from oldvalidation/reused source evaluations; no protected Boismortier source is admitted or queried.

Keep parent256files; save384and512weights/fulloptimizer/RNG. An interrupted run resumes at its latest saved384/512state, or reruns unsaved work from its preserved256parent. Completed arms are not retrained. The completed-invocation guard checks saved protocol and weight hashes and returns before data preparation or optimization; an actual second invocation reports zero additional updates. Weight/resume saving supports atomic temporary writes and a matching orphan weight from an interrupted save, preserving original checkpoints. No persistent scheduler is created.

Three new tests independently reconstruct shuffled carried-tail draws around update255/256/257/383/384/511, verify original cohort/request composition, and ensure a completed invocation neither prepares data nor mutates a report/weight.581tests pass. The independent verifier uses a separate deque/RNGsampler for every stream plus forward-scan interior source labels; allfour384→512segments match model and optimizer tensors bit-exactly(512replayed updates), with optimizer counters384→512,16native96output replays and1764genuine source-retention records across256/384/512. Verification replays are not new experimental training.

## Source learning curves

Numbers are retained genuine-repeat targets /70 and exact true-exit next pitches /71 on the old141TRAINsource contexts, not a human musicality score:

|Representation/seed|256|384|512|
|---|---|---|---|
|Wide17|70 /8|63 /42|70 /52|
|Wide29|69 /1|70 /36|70 /43|
|Octave17|70 /6|64 /32|70 /49|
|Octave29|70 /2|70 /37|70 /45|

The restored512continued-repeat counts show that these gains are not simply always changing pitch. Temporary384repeat-retention regressions also remain visible. Allsource-record predictions are archived, including Purcell real rests/long equal-tail cases. Budget sensitivity is demonstrated in this narrow setup; it is not proof that more epochs alone solve music quality.

## Fixed512raw outcomes, bothseeds

|Diagnostic|Wide256at256→512|Octave12at256→512|
|---|---|---|
|Real-prefix same24 /60|10→0|9→0|
|Real-prefix cycles /60|24→9|19→8|
|Real-prefix directional24 /60|38→27|38→43|
|Real-prefix physical endpoint contact /60|26→13|36→32|
|Cold same24 /30|0→0|0→0|
|Cold cycles /30|0→0|0→0|
|Cold directional24 /30|30→15|30→28|
|Cold physical endpoint contact /30|17→10|17→15|
|Real-prefix varied-duration cases /60|36→38|37→35|
|Cold varied-duration cases /30|17→0|13→15|
|Real-prefix positive-wait cases /60|0→0|0→1|
|Cold positive-wait cases /30|0→0|0→0|

All180final512trajectories complete96attacks, so same24removal is not an early-stop artifact. These are four evaluations of the same fixed30real/15synthetic starting cases, not180independent works. Wide17/29still have14/13real-prefix directional cases; octave17/29have22/21. Coldwide17still has12directional cases and wide29has3; octave17has13and29has15. No seed/milestone is selected as a musicality solution.

## Important remaining limits

Oldvalidation pitch accuracy declines: wide17 25.82%→22.18%,wide29 26.36%→24.45%;octave17 25.16%→23.37%,octave29 25.22%→24.33%. Improved repetition diagnostics and TRAINexit learning therefore do not establish general prediction improvement. The canonical source roster has not become broader or independently fresh.

The inherited five-block half-short mapping splits the third32block as complete16(full64requests)and addedBWV1002sixteen(sparse1/2/4/8/16/32requests). Thus **BWV1002receives no requested64event context**, and oldcomplete receives no explicitly requested short suffixes (naturally shorter prefixes/interior queries still exist). This is a documented design limitation, not an unreported data-label change or a causal proof. It is intentionally preserved here to isolate added budget. A future cohort-balanced context test must preserve source IDs/target labels/global request counts and have its own matched control; do not silently fix this mapping in a budget trial.

`new_train_source` evaluates full candidate views on admitted source positions; with this short-only new-cohort schedule it is a same-source full-context transfer assay, not an exact replay of every seen training input. At256some admitted anchor positions also had not yet been visited in a full pass. Record these distinctions when interpreting earlier “TRAINfit” labels; do not rewrite historical JSON.

Decision: **no promotion or installer**. In this fixed assay persistent24same-pitch failures are absent at512without any runtime note rule, but short cycles, directional drift, endpoint contacts, rhythm collapse and validation regression remain. Allweights, optimizer/RNG, source hashes, logs and failed outcomes are saved. The output remains one learned next attack; no source retrieval, output ranking/resampling, forced range/turn/rest or repeated-note ceiling. Minimum-Mac full-request latency and subjective musicality remain unverified. Existing Studio/backend is unchanged, and no background job is left running.
