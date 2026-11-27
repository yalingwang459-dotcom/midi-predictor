# v365–v368: verified augmented source trajectories and sequence preference

2026-11-27. Personal research only. No Studio/backend selection or installer update. Native decoding still returns one next note from all128 pitches with learned duration and wait; no output restriction, repair, reroll, retrieval or source copying.

## Data admission before training

The v360 preference collection failed its coverage requirement. v365 revisits collection using whole-prefix/whole-future transposition and uniform positive time scaling of existing TRAIN sources, preserving every interval, velocity, duration ratio and gap ratio. These are augmented views of the existing five source groups, not new compositions or additional independent works. Existing source/edition credits and restrictions remain; this does not establish commercial rights.

Candidates use verified24-note real futures, available input lengths2/4/8/16, pitch shifts−12/−7/−5/−2/0/2/5/7/12 and time factors1/2,1,2. Out-of-range pitches are excluded rather than wrapped. A frozen source-line/position hash round robin chooses at most64 original positions and512 candidate queries per group/seed. Actual frozen v363 forecast-parent greedy24 outputs supply negatives only when they contain16 same notes or16 alternating notes; the corresponding real continuation must lack that pattern. This is corpus/pattern-based weak preference, not a human rating or a uniquely correct next-note oracle.

The frozen admission threshold remains eight distinct queries per group and four same16 negatives spanning at least two groups. Per-seed mining still fails overall: seed17 counts16/16/16/10/5, with only two same16 negatives; seed29 counts16/16/16/16/9, with seven same16 negatives. The group order is CPE, Cavallini, Kopprasch, Quantz, Sitt. No claim is made that the original per-seed requirement passed.

A separate prospective v366 design pools actual negatives from both frozen parents. It deduplicates source position/length/shift/scale, prioritizes actual same16 negatives, retains at most two queries per original source position and16 per group, and applies the same numerical coverage thresholds. Both training seeds use this exact same off-policy pool. This shared-data design passes:77 queries over67 source positions, group counts16/16/16/16/13, nine same16 negatives spanning three groups. Input lengths2/4/8/16 have16/13/25/23 queries; negative origins17/29 have33/44 queries. The real positive paths retain46 adjacent repetitions, so positive supervision does not universally forbid repeated notes.

Independent v366 verification checks all136 raw pairs against original sources and regenerates every mined negative (3,264 notes), then rebuilds the shared selection exactly. It proves transposition/time-ratio/source continuity and retained coverage limits. No original DEV, Rieding or Arban material becomes TRAIN. It does not turn the heavily reused DEV set into a fresh blind test.

## Fixed controlled learning trial

v367 starts both seeds from their existing v363 forecast models. It adds no new model architecture. Both arms retain identical72-note main batches,18 sparse extra views, five group-balanced real-current queries and real-future auxiliary supervision. Original complete-note loss weights stay1/.25/.25 and future CE stays.25. Both add.1 mean positive-trajectory pitch CE, using the same77 augmented source positives.

The preference arm additionally minimizes:

`margin = ((logP(real24)-logP(mined24))-(logP_parent(real24)-logP_parent(mined24)))/24`, followed by `0.5 * softplus(-margin)`.

The imitation control computes the same branches with coefficient0 for that margin. Each seed uses its own frozen parent reference even when the negative originated from the other parent. Pair sampling cycles the five groups evenly with deterministic shuffled queues. All main, extra, future and pair draws, dropout seeds and token counts are matched within each seed. Four hundred steps per arm were frozen in advance: two seeds×two arms×400=1,600 candidate optimizer updates, with no metric-based early selection or negative refresh.

Each path contains24 causal queries. Only previous notes enter the last16-note encoder; actual full observed branch history supplies repetition progress, including after the visible16-note window fills. No future target enters its own input. Path likelihood scores pitches only: transposed/scaled real timing need not be an output-vocabulary class. Durations/gaps remain legitimate past context and ordinary full-note timing supervision remains active. Branch forwards use evaluation mode with gradients to avoid trajectory dropout noise, while ordinary supervised forwards retain training dropout. The original pair labels are a weak preference, not a claim every different pitch is musical.

Reference generation follows the actual CPU thread state: four threads for seed17 and one for seed29 after first-seed native evaluation; optimizer updates use four threads. The verifier reproduces this explicitly rather than changing saved reference values to hide floating-point differences. Native inference remains one thread, unchanged from prior trials.

Sequence preference is a revisit of an earlier unsuccessful objective on the current representation and verified shared data; it is not claimed as a novel algorithm or a guaranteed cure. Fixed negatives can become stale, and a sequence likelihood can fall without greedy decoding leaving a cycle. The independent native tests and v368 read-only audit address those distinctions.

## Results: rejected, no loop cure

| Seed / arm | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Exact exit /62 | TRAIN relative margin | Exact64 max new same | Exact64 same24 cases | Exact64 AB8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|17 imitation|316|143|20|12|0.191|64|1|37|
|17 preference|310|137|15|11|5.140|64|1|48|
|29 imitation|329|140|22|7|0.312|64|1|1|
|29 preference|312|142|20|9|4.375|64|1|0|

All four models still generate64 C4 notes after the exact two-C4 prefix (each0.375seconds, velocity80, no gaps). Every candidate fails frozen acceptance checks. Preference changes parameters and substantially improves the relative score on the TRAIN pairs, but there is no stable held-out improvement versus imitation, and seed17's exact64 AB8 rises to48/55 versus37/55 in imitation and5/55 in the parent. Seed29 has fewer AB8 cases but retains the C4 failure and loses source retention. Fewer loops of one type cannot establish musicality or qualify either candidate. All four retain the old TRAIN exit/continuation fit: exact exits153/154/157/158 of173 and genuine repeats113/113 in every arm; new TRAIN exits55/55 and genuine repeats95/95 throughout. This is a generalization/closed-loop failure despite successful rehearsal, not evidence of zero optimizer activity.

## v368 read-only fresh-rollout audit

All77 augmented TRAIN queries are regenerated under every final model, using the same raw greedy24 engine. These are in-sample queries, distinct from the55 ordinary exact-prefix checks above. Same16/AB16 refer to fresh24-note continuations and can be stricter than the AB8 count above.

| Model | Fresh same16 | Fresh AB16 | Either /77 | Loop pitch path differs from mined negative | Unchanged pitch path /77 |
|---|---:|---:|---:|---:|---:|
|imitation-17|1|21|22|11|11|
|preference-17|0|7|7|7|0|
|imitation-29|0|25|25|13|12|
|preference-29|1|4|5|5|0|

Preference reduces fresh loops on its own training queries compared with imitation, so it is not accurate to claim that no learning happened. However, every remaining preference-loop pitch trajectory differs from its fixed mined negative. This is direct evidence that the frozen pool does not cover all newly produced loops. It does not by itself prove stale negatives are the only cause, nor does an in-sample reduction demonstrate generalization. The ordinary C4 failure persists despite large TRAIN margin gains.

The next justified research question is whether prospectively refreshed, source-grounded rollout coverage can generalize while retaining genuine repetition and source prediction. More steps on this fixed77-pair pool or a larger TRAIN margin alone are not an acceptance criterion. Any follow-up must keep a matched control and reject newly moved cycles; there is no instruction to ban repeats or substitute notes at inference.

## Preservation and verification

The shared-data verifier completed before the first v367 optimizer update. Protocols pin producer implementations, parents, pair archive and draw hashes. Every candidate has a committed initial/final/optimizer archive and per-step losses, tokens and RNG digests; intermediate checkpoints remain external. New trajectory contexts have no source-ID/model-negative-origin feature. The frozen parent references and actual generated traces are retained alongside the source pair pool.

The v368 separate verifier independently recounts every saved pattern and checks 7,392 note-on/off pairs, regenerates 264 selected fresh pairs exactly, and reconstructs relative margins within1e-5. Other fresh paths are structurally checked and were generated by the audit, but are not all independently regenerated a second time.

The completed trainer is not an unattended scheduler. Its original reference-generation thread state is recorded above; use the separate verification entry point for replay rather than rerunning a completed main and overwriting pinned references. This run does not establish days of background execution after the session, minimum-Mac latency, listening quality, blind cross-style success or commercial clearance.

The separate v367 verifier completed all1,600 replay updates exactly, including every loss/token/RNG trace and final model/optimizer state for all four archives. It independently checks3,696 causal path contexts and96 scalar chain-likelihood terms, zero reference margins and nonzero ranking gradients in both parents. It checks113,088 raw curve queries (maximum NLL difference 2.97e-07) and2,640 scalar repeat decisions. All17,568 final ordinary/F5 note pairs are checked and1,056 selected pairs regenerated exactly; all14,080 exact64 pairs are checked and768 selected pairs regenerated exactly. Every saved gate and comparison is rebuilt. These reproducibility checks certify execution and measurements, not musical quality. All four candidates remain rejected.
