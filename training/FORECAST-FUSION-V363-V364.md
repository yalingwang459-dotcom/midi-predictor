# v363–v364: predicted-future connection versus capacity controls, rejected

2026-11-27. No Studio/backend selection or installer update. Every inference query still returns one next note.

## Controlled question

v362 future heads learned actual future pitch targets, but native next-note inference never called them. This trial tests a learned connection from those predictions into the current-note representation. It supplies no actual future information: all forecasts are deterministic functions of the current observed state. New nonlinear readout capacity alone could explain any gain, so a generic-feature control is included.

Two seeds start from their v362 future-arm weights, including the trained future2/4/8/16 heads. All three modes add the same zero-initialized512→256 learned connection and the same frozen random4×255×256 buffer. Current outputs are initially unchanged. Forecast mode uses the four learned future-head softmax distributions; generic uses random-projection softmax distributions of the same past hidden state; zero uses zeros. Both feature families are computed in every mode, centered at1/128 and RMS-normalized with a numerical floor. The normalization is internal representation processing, not a pitch restriction or output modification.

Generic and forecast have the same active connection width and trainable parameter count; every mode also keeps the same trained future heads and future supervision. This controls added capacity better than zero alone, but feature distribution/gradients differ, so it does not perfectly isolate semantic future knowledge. Frozen random matrices are in every archived state and never optimized.

The encoder first computes a causal base state, forecasts from that base, and then the current fused state. Auxiliary true-future CE supervises forecasts from the BASE state, matching the actual forecasts consumed by the connection; it does not accidentally supervise a second forecast from an already fused state. Current pitch/duration/wait and interval auxiliary heads use the fused state. Native output stays raw128-pitch decoding; no search, forbidden notes, repetition cap, reroll or post-prediction substitution.

## Budget and data

Three modes×two seeds×400steps=2,400 new candidate updates. Same main72, sparse extra18 and five group-balanced genuine current queries per step, all TRAIN-only. Main full-note coefficient1, extra0.25, five-query current loss0.25 and real future loss0.25 in ALL modes. Same per-step RNG and examples/input-note counts; identical masks on semantic positions or identical backward kernel time are not assumed. Four hundred is the fixed budget for every new arm, not a claim of equal per-arm budget to the earlier600-step trial.

The same verified17,877-position real-future dataset is reused, with labels at2/4/8/16 and source continuity proved in v361/v362. No new pieces, generated preference targets or test-specific inputs are trained. Existing source/edition credits and personal-research restrictions remain. There is no new blindly held-out validation set, and Rieding remains one work.

## Results: no cure

| Seed / mode | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Exact exit /62 | Exact64 maximum new same | Exact64 cases with24 same | Exact64 AB8 cases |
|---|---:|---:|---:|---:|---:|---:|---:|
|17 zero|302|144|13|13|64|1|3|
|17 generic|298|143|17|13|64|2|3|
|17 forecast|311|149|18|9|64|1|5|
|29 zero|323|127|22|12|64|1|0|
|29 generic|322|128|22|16|64|1|1|
|29 forecast|322|128|21|13|64|1|2|

All six models still generate64 consecutive C4 after the exact two-C4 prefix (0.375seconds each, zero gaps, velocity80). Both forecast models fail the fixed loop gate, plus source/NLL or reasonable-repetition retention checks. All retain TRAIN exit/continuation fit, demonstrating that this is not a failure to execute learning or fit those rehearsed cases.

The connection actually learns: generic weight norms0.787/0.782 and forecast0.537/0.543 versus exactly0 in zero modes. Forecast improves some source scores over both controls in seed17, but seed29 matches generic overall pitch counts and loses one reasonable repetition; it does not consistently beat the capacity-matched control. Exact-exit accuracy is below generic in both seeds. Neither source gains nor nonzero weights establish musicality.

A direct predicted-future connection therefore does not solve the current looping behavior in this design. The predictions add no new observation and do not automatically teach the actor to avoid its own long generated loops. This does not prove every planning or sequence objective fails. Any next experiment must ground its labels and directly assess closed-loop behavior; the failed five-group preference coverage from v360 remains a limitation, not permission to invent an alternative note or silently relax its gate.

## Acceptance and preservation

Frozen criteria retain own-parent/matched-control source correct/NLL/cohorts, TRAINexit>=70%/continuation>=90%, F5generatedSame8=0, no ordinary generated24, and no24same in all55 exact-prefix64 continuations. Exact64 AB8 regression is also rejected. The inherited `progress64/generated24` label refers to all55 exact inputs here. A local metric pass would still not establish listening quality, blind cross-style performance, minimum-Mac latency or commercial clearance. No candidate is selected for Studio.

## Numerical influence audit and independent verification

The descriptive v364 ablation holds each trained forecast model fixed and zeroes only the connection input on55 frozen current queries. Maximum current-pitch logit differences are1.734/1.480 and argmax changes on7/55queries in each seed. The connection therefore has a numerical effect; this is not a music-quality pass or a released decoder change. The tested C4 continuation still fails in the normal forecast mode.

All2,400 new updates independently replayed exactly across processes, including every loss/input-token/RNG trace, final weights and optimizer. Six full initial/final/optimizer archives checked. Initial outputs neutral in all three modes; frozen random buffers exactly unchanged; zero connection remains zero and both active connections learn. Source/curve/gates recomputed; independently encoded/differently batched raw curves check226,176queries(maxNLLdelta4.271e-7) and3,960scalar repeat decisions. All26,352 final native/F5 pairs structurally and visibly checked,1,584selected pairs regenerated exactly. All21,120 final exact64pairs checked with24step prefixes matching ordinary outputs,1,152selected extended pairs regenerated exactly. Remaining pairs are not claimed regenerated. The unchanged v361 data provenance reuses the already verified429,048truefuturelinks, not new source collection.

Receipts: `reports/forecast-fusion-v363-verification.json`, `reports/fusion-influence-v364-audit.json`. Intermediate checkpoints remain external; complete initial/final/optimizer archives are preserved, not an entire workspace backup. No Studio/Mac/listening/blind/commercial approval.
