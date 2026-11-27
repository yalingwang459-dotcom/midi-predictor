# v356–v359: loop-state diagnosis and observed-progress input, not qualified

2026-11-27. No Studio/backend selection or installer update. Raw inference still returns one next note per query.

## Current-loop diagnosis

v356 replays all55 frozen ordinary greedy cases for each of four v354 models:5,280 pitch/duration/wait queries, no optimization or newly sampled notes. Unlike the older diffuse-repeat v326 finding, the current two sparse candidates become very confident in the failing C4 path. Initial repeat probabilities are46.91%/45.86%, the largest individual note probabilities even though total change mass exceeds half. By the16-note observer they reach96.18%/98.84%.

For the actual `short2-input9-stream17` case (two C4, each0.375seconds, zero gaps, velocity80), after14 generated notes the next16-note observer state equals the current state exactly, including pitch, interval, duration, wait, velocity and length. Subsequent deterministic decoding returns the same complete event. This establishes persistence for these exact policies/states, not why the first wrong choice was learned or a universal sole cause. v356 independently recomputes all5,280 probability/three-head queries, checks actual tensor equality rather than relying on hash collision assumptions, and verifies17 state-cycle cases including two one-state fixed points.

## Controlled representation trial

Start from the existing unqualified v354 sparse parent per seed, not a newly selected good checkpoint. Both arms add the same512 zero weights, projecting two observed features into the final256-dimensional GRU state: log1p(consecutive same-pitch note count) and log1p(elapsed quarter beats within that run). Elapsed includes completed durations and gaps inside the run, excluding the gap before the run begins. No threshold commands a change; all128 pitches remain available. Control zeroes these features. Treatment learns their projection through the existing complete-note objective.

Source queries compute features only from the supplied source view, without target/work/class inputs. Native sequential decoding can use the entire actual observed history for run count/time, including notes outside the16-note window. This adds causal runtime information beyond the original observer; it is not solely an optimization change. All185,190 original source pitch-logit queries per seed are initially bit-exact to the parent because the projection begins at zero; initial ordinary/F5 native traces are also exactly preserved.

Related explicit run-cue v255, progress v204 and persistent-memory v180 attempts already failed in older representations. This is a new matched test in the current complete-note lineage, not an untried universal cure. The maximum observed TRAIN run is12; counts beyond12 are extrapolation, not synthesized supervised examples. Source supervision at high counts is sparse. Supplying progress does not guarantee that learned weights will use it musically.

Four600-step runs=2,400 new candidate updates. Same next552 expanded v340 batches plus48 wrapped batches, same new18 authentic sparse-length extras per step (separate357000 RNG), main weight1 plus extra0.25 complete-note loss. Fresh AdamW1e-4 and same per-step dropout seed as the reused v354 training function. Both arms see identical examples/targets/budgets and model size; only observed-progress input is enabled. No teacher, fabricated successor, excluded pitch, repeat cap, reroll or post-prediction edit.

Source/curve/native retention is against each own v354 parent and matched control, with TRAIN exit>=70%, continuation>=90%, F5 generatedSame8=0, no ordinary generated24, and eight unlabelled64-note C4/F5 probe continuations. Source sparse curves require no regression, not a new2pp gain. The inherited comparator serializes a legacy `gain_at_least2pp` key even when called with threshold0 here; interpret that Boolean as zero-threshold non-regression and use the numeric accuracy gain. No2pp gain is claimed by this trial. New views of reused DEV are not fresh work-level validation.

## Results and the timing-matched follow-up

| Model | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Old TRAIN exits /173 | Ordinary max new same (sample/greedy) |
|---|---:|---:|---:|---:|---:|
| Zero17 |312|132|20|146|22/19|
| Progress17 |314|133|20|146|22/19|
| Zero29 |304|122|19|150|21/6|
| Progress29 |303|122|19|150|21/6|

All retain TRAIN exit/continuation gates; legitimate TRAIN continuations113/113 and95/95. Progress projection norms become0.1054/0.0810 versus exactly0 in controls, proving real learned parameter changes, not a guarantee of beneficial decisions. Native C4 sequences in the two arms are identical per seed. Other source metrics/NLL and reasonable DEV repeats regress against the parents; no model qualifies. Early changes in C4 are also present in controls and cannot be attributed to the feature.

The preregistered eight64-note probes used0.75-second notes and have maximum generated run6 in all final arms. That is not the exact failing ordinary prefix, whose notes last0.375seconds. Moreover, in the24-note ordinary view seed17 emits five C4 then19 F4; the horizon ends while it is still repeating F4. This concern motivates v359, explicitly a post-trial supplementary audit, not a change to preregistered gates or a fresh test.

v359 extends ALL55 original ordinary greedy inputs to64 outputs, preserving exact pitches, durations, gaps and velocities. Both parent models generate64C4 on the exact failing prefix. Both seed17 final arms generate five C4 followed by59F4, still a long same-note failure; seed29 final arms enter a sustained D4/F4 alternation. The feature does not supply a demonstrated cure for either repeated-note or motif looping. A change of repeated pitch is not recovery.

This distinguishes three issues: local greedy choices can amplify into confident loops; truncation can make inputs exactly stationary; adding an observed counter alone still does not teach appropriate continuation in this experiment. None is certified as the sole cause. Future work should audit source-linked sequence-level learning objectives against previous trajectory/future-auxiliary trials, keeping real continuation evidence and legitimate repetition, instead of another count-only tweak or fabricated next note.

Existing source contracts/credits and personal research restrictions remain. No human music, minimum-Mac latency, blind cross-style or commercial approval. Full initial/final/optimizer archives are preserved; intermediate snapshots remain external, not a complete workspace backup.
## Completed verification and preserved evidence

The2,400 new candidate updates are independently replayed with exact losses/main+extra token traces/RNG hashes/final weights/optimizer/RNG; four full initial/final/optimizer archives verified. All185,190 source progress features are independently reconstructed from real note lists (max delta1.193e-7), TRAIN maximum12 confirmed, and native uncapped features checked against complete raw observed histories. Projection weights remain exactly zero in controls and become nonzero in both treatments. Initial ordinary/F5 traces match the prior parents exactly.

Independent raw-note/different-batch curves verify169,632 queries (max NLL delta3.765e-7), plus2,640 scalar repetition decisions. All26,352 initial/final ordinary/F5 pairs are structurally/visibly checked;1,584 selected pairs regenerated exactly, explicitly including the original C4 greedy case. All3,072 pairs in the original eight-probe64-step family are regenerated exactly. Other ordinary/F5 pairs are not claimed independently regenerated.

For the supplementary exact-prefix v359 audit, all21,120 extended pairs are checked; their first7,920 pairs match the corresponding frozen24-step outputs exactly. A further1,152 selected extended pairs (including the exact C4 case for all six models/phases) are regenerated exactly; other extended pairs are not claimed regenerated. Full raw traces preserve the F4 shift and D4/F4 oscillation. Receipts: `loop-state-v356-verification.json`, `observed-progress-v358-verification.json`, `exact-prefix64-v359-verification.json` under `reports/`.
