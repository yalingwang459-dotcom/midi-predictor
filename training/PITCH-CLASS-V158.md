# v158 — first-reference pitch-class code under source-interior learning

2026-11-13 (Asia/Shanghai). Two new256update trials(512experimental updates). Cached matched controls are v157source-interiors/seeds17and29, not the v157final-only arm. No source admission, runtime output correction, Studio update or scheduler.

## Controlled representation test

Use exactly the same initial tensors, true source labels, half-short source schedule, frozen core, source-interior row-normalized objective, optimizer/loss weights, parameter shapes and all-query implementation. Change only the two-channel first-observed pitch code period256→12. The original register and adjacent interval inputs stay intact, all255relative pitch classes remain available under the same physical MIDI support, and no tonic/key/chord/turn is assigned. The first observed pitch is a coordinate reference, not an asserted tonic. Checkpoints carry explicit model metadata because identical parameter shapes do not imply identical forward semantics.

v136already tested octave code and failed/mixed under last-reference/final-only supervision. This is a conditional interaction trial under a first-reference, source-interior objective, not a generally new octave-code cure. Both seeds/0,128,256milestones retained. No selection of a preferred seed.

Four preflight tests verify: the new adapter with period256is bit-exact to frozen v157with nonzero random code/output weights; period12equates an octave shift of a nonreference note while leaving actual input register untouched; future note/clock mutations cannot alter earlier queries, including a leading rest and MIDIzero reference; unsupported periods are rejected.578total tests pass. Independent optimizer replay uses a separate forward-scan source-label reconstruction:256final-half updates and8native96trajectories match model/optimizer and outputs exactly.

## Allpaired final outcomes

|Raw96diagnostic|Cached wide256|Octave12|
|---|---:|---:|
|Real-prefix same24 /60|10|9|
|Real-prefix cycles /60|24|19|
|Real-prefix directional24 /60|38|38|
|Real-prefix endpoint contact /60|26|36|
|Cold same24 /30|0|0|
|Cold cycles /30|0|0|
|Cold directional24 /30|30|30|
|Cold endpoint contact /30|17|17|
|Real-prefix duration-variety cases /60|36|37|
|Cold duration-variety cases /30|17|13|
|Any positive-wait case, real /60 and cold /30|0 / 0|0 / 0|

All90newtrajectories complete96attacks. A small real-prefix cycle reduction is accompanied by more endpoint contacts, and every cold trajectory still contains long same-direction steps. Thus this is not a repetition/musicality solution; no promotion. Source match is not an aesthetic score or minimum-Mac latency certificate. The oldprotected work groups remain untouched for training, and these reused evaluation cases do not establish untouched cross-style generalization.

## Genuine TRAIN-repeat retention

Read-only retention covers all141old real repeat-tail positions(70continued repeats,71true exits)and6Purcell equal-tail witnesses permodel. Purcell tails include actual source rests and are not all uninterrupted attack runs. There is no generated-history source label. Both encodings/seeds use the actual source contexts and the same real next-attack targets; change classification and exact pitch are recorded separately.

|Encoding/seed|Old genuine repeats retained /70|Old true exits classified change /71|Old true exits exact pitch /71|Purcell repeats /2|Purcell true exits exact /4|
|---|---:|---:|---:|---:|---:|
|Wide17|70|17|8|2|2|
|Wide29|69|4|1|2|1|
|Octave17|70|15|6|2|2|
|Octave29|70|8|2|2|0|

Cold same24disappearance therefore does not mean the model has learned genuine source exits. The low TRAINexit fit motivates a separately predeclared budget-learning-curve trial from saved model/optimizer/RNG states for **both**encodings/bothseeds, rather than more arbitrary representation changes or selecting a favorable current result. Historical v125also showed late source-exit learning but does not guarantee it here. Do not retroactively rewrite this fixed256update experiment or claim that more epochs alone are a cure. Allresults remain archived; no installer or persistent background job.
