# Input compatibility, width and coverage v335–v338

2026-11-26. Research only. Studio code, model selection and installers are unchanged. No musicality, commercial-rights or minimum-Mac latency acceptance.

## v335: distinguish incompatible labels from failure to learn

The audit uses actual past-only float32 input tensors at requested context length16, including the normalized first wait/interval. Across9,315 TRAIN positions there are7,386 distinct inputs and41 groups with conflicting next-pitch labels. The maximum deterministic top-1 memorization count is9,271. An independent verifier reconstructs the features from source fields rather than reading the trainer's tensors.

A diagnostic choice of labels can preserve every one of the1,161 observed adjacent-same-pitch TRAIN targets and still get168/173 old-domain repeat exits,55/55 new-domain exits, and all113/95 repeat-continuation cohort targets correct. Overall it gets9,268/9,315. This is a TRAIN label-compatibility witness, **not a trained predictor or generalization claim**. No lookup model is exported, used for training, or used to generate notes. It does not prove a particular encoder can fit the targets. It does show that the reported TRAIN failure is not simply forced by a wholesale contradiction between repeating and changing labels.

## v336: matched width trial and initialization bug

Width128 control (297,884 parameters) and width256 model (976,156 parameters) start from each seed's v333 balanced final model. Input embeddings remain the same; input projections, recurrent hidden dimensions and corresponding conditioning/output dimensions are widened. Units are duplicated and outgoing columns split, with paired zero-sum0.001 noise to break symmetry. Initial eval hidden/head differences must remain below the fixed3e-5 float32 bound on all66,492 source views. All165 initial sampled/greedy trajectories per model must reproduce the parent exactly before training.

Both widths receive600 identical v333 balanced TRAIN batches of72, fresh AdamW3e-4, and the same full pitch/rhythm/interval objective. This intervention changes parameterization, symmetry breaking and training dropout draws as well as width; it is not pure capacity isolation. No repeat/action head, repeat cap, interval limit, reroll or pitch correction is added. All128 next pitches remain available. Raw weight storage is about1.2MB/3.9MB, excluding runtime and activations; this is not a Mac benchmark.

The four original v336 models ran2,400 candidate updates and2,400 exact in-process replay updates. Source metrics/final archives/native outputs are independently checked. **The original widened initialization is not independently reproducible and these legacy widened trials are rejected.** Safetensors load dictionaries do not promise parameter iteration order; `widen` consumed one sequential random stream over `state.items()`. Changing map order changes which random perturbation goes to which parameter. The original full widened initial state was not saved, so independent reconstruction cannot certify that particular noise realization. Width128 controls do not use this operation and are unaffected.

The verifier first enforced bit equality of a float32 maximum approximation error, stronger than the already-fixed3e-5 criterion. Standardizing threads alone did not fix it. Aligning the comparison with the unchanged bound then exposed mismatched unused pitch-head initialization, which led to the actual unordered-noise bug. Three failed verifier logs are retained. No model scores/weights, source labels or acceptance thresholds were edited to hide the problem. Final-artifact verification of legacy models is explicitly narrower than initialization reproducibility.

## v338: canonical repair and fresh wide trials

The corrected function visits parameter names in sorted order. It verifies bit equality with reversed input-dictionary order, stores the complete initial safetensors file, and compares that file's SHA against an independently generated file in a fresh Python process. Full initial weights, final weights and optimizer/RNG/loss history are archived together.

Two new width256 models each run the same600-step experiment from the same v333 parents, adding1,200 new candidate updates. The existing width128 controls are reused, not retrained or counted again. A separate verifier process restores the archived initial state and reexecutes all1,200 updates, checking every loss, final parameter, optimizer buffer and RNG state exactly. The producer's immutable `independent_replay_pending` field is resolved by the separate verification report, not overwritten.

Fixed gates remain: at least70% exact TRAIN repeat-exit accuracy in both domains, at least90% TRAIN continuation accuracy, and no TRAIN background accuracy regression against the v333 parent. DEV correctness/NLL/cohorts and per-suite sampled/greedy Same8/AB8 retention are additional requirements. Comparisons with rejected v333 parents and matched controls are local diagnostics, not sufficient overall readiness. No checkpoint is selected using DEV. Exact next-pitch accuracy measures retention; it is not a complete definition of musicality.

Both corrected wide models pass the coupled TRAIN fit gates, but every candidate still fails DEV/native retention. Results after independent cross-process replay:

| Seed / model | Old TRAIN exits /173 | New TRAIN exits /55 | Old TRAIN continuation /113 | New TRAIN continuation /95 | Old DEV exits /62 | Old DEV continuation /63 |
|---|---|---|---|---|---|---|
|17 / narrow control|107|53|112|95|10|23|
|17 / canonical wide|123|54|113|95|10|20|
|29 / narrow control|126|55|108|95|3|39|
|29 / canonical wide|139|55|110|95|4|31|

Additional optimization helps the narrow control too (seed29 passes TRAIN fit); the result cannot be attributed uniquely to capacity. The wide models improve TRAIN exit accuracy while keeping97–100% cohort continuation accuracy, but old DEV continuation accuracy remains much lower. This is not preserved musical repetition across new pieces.

| Seed / model | Sampled Same8 / AB8,110 cases | Greedy Same8 / AB8,55 inputs |
|---|---|---|
|17 / narrow control|3/1|0/4|
|17 / canonical wide|2/0|5/6|
|29 / narrow control|5/0|0/14|
|29 / canonical wide|3/1|1/7|

The corrected wide tests contain no24-note identical-pitch trajectory. However, maximum identical runs are10/12 notes in sampled/greedy seed17 and12/8 in seed29. Greedy strict-direction runs occur in47/55 and23/55 cases, and primitive four-pitch motifs in1/55 and6/55. These descriptive flags and poor DEV retention prevent a musicality claim.

Same8 means an eight-note identical-pitch run; AB8 is eight alternating pitches. Each trajectory produces24 notes. Fewer repeats in one mode/seed is not a solution, and all local source/native gates still fail. Exploratory wider-pattern/max-run details are in the verification reports, not preregistered aesthetic gates.

## v337: source coverage limits

This descriptive audit uses one L16 view per actual source position, avoiding sixfold context-view inflation. Group identities are split units and need not be individual pieces. All11,082 TRAIN/development positions and12 profiles are independently checked; there are zero optimizer updates or model queries.

| Domain / split | Positions | Source groups | Repeat-continue cohort | Groups in that cohort |
|---|---:|---:|---:|---:|
|Old vocal TRAIN|4774|50|113|20|
|Old vocal DEV|1240|10|63|7|
|New instrumental TRAIN|4541|1|95|1|
|New instrumental DEV|527|1|0|0|

The new instrumental TRAIN group is the Torinesi collection, using duet parts/segments, not a certified independent unaccompanied-solo corpus. DEV is the Rieding group already repeatedly inspected. Cavallini material admitted in another lineage is not used by these controlled trials. One old DEV group supplies34/63 continuation-cohort targets. Group concentration is descriptive; it does not prove a root cause.

Here repeat-continue/exit means the next target after a source run of **at least three identical pitches**, not all adjacent same-pitch targets. Instrumental DEV still has28 ordinary adjacent-same targets; it lacks the longer-run continuation cohort. Old DEV has287 adjacent-same targets, of which63 are in the continuation cohort. The coverage gap cannot be described as 'no repeated notes in instrumental DEV'. These data cannot establish cross-style continuation generalization or minimum-Mac quality.

## Recovery and next priority

Legacy v336 final model/optimizer archives and failed verifier logs remain under `wide-notes-v336/`. Corrected archives under `canonical-wide-v338/` also include full initial weights. Parent backups and v323 dataset/vocabulary are already committed. Intermediate checkpoints remain external; this is not a whole-workspace backup. Source roles, reused DEV and previous licensing limitations remain unchanged.

The next priority is independent source-group coverage of legitimate repetition and exits, and generalization checks that retain both. Larger-network TRAIN fit alone is not evidence of musicality, and a failure of these trials is not proof of a unique universal cause. Do not promote a policy merely because its repeated-pitch count is low.

## Final verification accounting

Usable matched training comprises1,200 narrow-control updates plus1,200 corrected-wide updates. Another1,200 actual legacy widened updates are preserved as rejected initialization trials. Total actual attempted candidate updates:3,600; total replay updates:3,600 (legacy v3362,400 in-process, corrected v3381,200 independently in a fresh process). Reused controls are not newly trained twice.

All23,760 final native pairs across the six archived attempts are structurally checked;864 selected pairs are independently regenerated, others are not. The23,760 initial parent-output pairs replayed for behavior equivalence are separate checks, not new repertoire or final model output gains. All four legacy final archives have artifact/source checks, with the initialization limitation explicitly retained; the two corrected archives include and verify initial/final/optimizer/RNG state. Full source/fit/gates are recomputed. Initial probabilities/heads use the original3e-5 numerical bound, never a widened threshold. Neither the historical bug nor its repair changes the conclusion that no model qualifies for Studio.
