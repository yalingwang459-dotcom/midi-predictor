# v134: source-feed and full-prefix audit of the remaining frozen-model failures

Read-only: all four fixed512joint(v131)/frozen(v133) models, both seeds, all30reused prefixes each and96attacks. Reconstruct every pre-decision context from real notation/timing and verify all four event-head choices against saved events.11520native conditional decisions plus96112source-fed decisions(22101TRAIN+1927reused reserved positions per model). No new data, optimizer updates, production changes or output repair.

## The three remaining same24cases are different

All occur in seed29frozen; seed17has none. Step numbers are1-based generated attacks. Markers include the first decision, first generated attack of the first qualifying24run, and the decision completing it. The archive retains all96steps/full-input hashes, not only selected markers.

| Roster/work | First24run begins | Repeated MIDI pitch | Source first pitch decision | First pitch/rhythm divergence within32 |
| --- | ---: | ---: | --- | --- |
|12/Telemann Canonic Sonata2|15|60|Actual−5, model−5: first pitch matches|2/6|
|25/Schubert D257|1|71|Actual0, model0: initial repetition is genuine|2/2|
|26/Schubert D257|1|71|Actual−2, model0: first source exit missed|1/1|

These are three prefixes from two reused work groups, not three independent new compositions. Case25must not be fixed by forbidding its first repeated pitch: that note agrees with the actual source. Case26already fails at the original context; case12begins with a correct actual source interval and diverges later. After divergence, original source successors are **not** correctness labels for the generated histories.

At the decision completing the24run, repeat probabilities are91.84%,80.31%,74.96%respectively. The first24window starts are not universal loop onsets including observed prefix. Case12already has an earlier nine-equal-attack observed tail before changing57→60at generated15; it later stays at60. This shows why counting only24does not certify useful melodic behavior.

No exact full9channel float32TRAINcontext match exists at these source/entry/confirmation markers. Exact hashes include all actual window rows, window length and anchor. Lack of an exact match is expected on heldout music and is not proof of the sole failure cause, a license to copy source labels, or the same claim as partial motion-suffix support fromv126.

## The long-step failure also exists on real TRAIN histories

Using the historical v123criterion of at least8observed adjacent one/two-semitone intervals in one direction, existing TRAINhas262positions:13old,232horn,17complete,0Purcell. Actual next motion categories are176continued same-direction steps,82opposite-direction intervals,1same pitch and3same-direction larger intervals. Genuine extensions and turns both remain; no aesthetic rule says a scale must always turn after8steps.

| Model | Actual opposite direction recognized /82 |
| --- | ---: |
|17joint|18|
|17frozen|14|
|29joint|6|
|29frozen|9|

These count direction-category recognition, **not exact next-pitch correctness**. Frozen models recognize only14/82and9/82actual reversals on true source histories. Thus generated-state accumulation is not the only place where long-direction learning fails. That does not establish a unique architecture/data/decoder cause or prove that oversampling will help.

Both frozen models still distinguish all4Purcell long-repeat exits from its2continued repeats, while this TRAINpool has no>=16equal-tail positions. It has10>=16directional-tail positions, all in the horn cohort; other TRAINcohorts have none. The four-source-exit gain therefore does not prove robust handling of much longer generated contexts.

All10introduced directional24cases relative to joint training are retained in the summary:5each seed. Their generated run starts range1–65, and all mismatch source pitch/rhythm within the first4/3events respectively. This is descriptive source divergence, not a claim that an alternative valid melody must copy the original. Whole histories and true source rhythms are preserved for comparison.

## Verification and next controlled experiment

A second process reproduces all96112source and11520native conditional records byte-for-byte. This is a deterministic rerun of the same implementation. Additional12cold original-decoder96replays and68single-context source checks pass; maximum batch128versus single probability/margin error3.815e-6within1e-5. This extra check guards against treating batching roundoff as learning. No optimization or new heldout-group query occurred. BoismortierOp40remains untouched.

v135will test source learning, not a forced-turn decoder: keep architecture, frozen original core, initial states, total source cohort doses and original repeat/Purcell streams. Replace8of each32ordinary old/horn/complete positions with a full shuffled traversal of that same cohort's actual observed8step-tail positions, **without target-category selection**. All262positions, including legitimate continued steps, are included. Cached v133controls retain the identical initialization, total128batch and original source schedules. The altered24/128positions change per-work/position exposure; cohort totals and104common positions stay fixed. Both seeds/all checkpoints and all failure counters must be reported. A lower directional count alone cannot authorize deployment.
