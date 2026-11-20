# v204 causal contour-input continuation, 2026-11-20

Both candidates fail acceptance. Some post-training real-prefix diagnostics improve, but neither the frozen gates nor general musicality is established. No Studio model, installer or accompaniment model changes.

## Evidence and frozen experiment

The source audit reports the longest strictly same-direction motion per actual source line: Bach movements11,10,7,7intervals; Quantz4; Foster5; Playford6and6; historically reused Grieg development3. These are descriptive statistics, not a universal composition rule. Whole-line flags cannot be directly compared as independent rates against24note generated sketches. They motivate examining the newly frequent12interval one-direction motion in v203.

Both seeds start from their own fixed v203relative final checkpoint. The48unit GRU gains eight input columns, initialized to zero, so both zero-input control and contour-input candidate initially reproduce the parent's outputs. Both have32,829parameters. The eight causal features are displacement from the first observed pitch, distance from observed minimum/maximum/mean, observed upward/downward/repeated interval fractions, and log observed-history length. They depend only on the available prefix and are transposition invariant. Batch-history boundaries reset features. There is no target-dependent contour feature, lookahead, output correction, forced turning point or repeat cap.

The protocol is written before optimization. Both arms receive512fresh AdamW updates at0.001,clip1,60queries balanced across the same five works per update, using identical source IDs and runtime suffix lengths1,2,3,4,8,16,32. There are no new works, fabricated successor labels or generated-history targets. Both seeds at fixed final512must pass the old gates against their matched zero-input control AND own v203parent. A stricter additional criterion requires no direction12or constant-interval8cases on the frozen12sketches; no criterion is relaxed after outcomes. The Grieg119positions and sketches have been reused historically; they are not blind or cross-style/listening evidence.

Research cache advancement rebuilds from stored observations to retain exact cumulative contour information. This is correctness-oriented research code and is not integrated into Studio or certified for low-end Mac latency. Full-source evaluation can have histories longer than the32note training suffixes; that distribution difference is a limitation.

## Fixed-final results

| Measurement | Zero17 | Contour17 | Zero29 | Contour29 |
| --- | ---: | ---: | ---: | ---: |
| TRAIN full-history pitch accuracy |34.30%|35.00%|34.62%|35.06%|
| TRAIN genuine-repeat accuracy |7.25%|7.97%|23.91%|24.64%|
| Development3/4-note pitch accuracy |15.97%|17.65%|17.65%|18.49%|
| Development3/4-note pitch CE |3.0655|3.0594|2.9686|2.9636|
| Frozen sketches with direction12 |1|1|0|0|

All12sketches complete24acceptances per run, with no four-identical, eight-identical, alternating8or constant-interval8flags. Neither candidate resolves a failed same/alternating control case; pitch CE gains versus matched control are0.00610and0.00502, below the predeclared0.02minimum. Both therefore fail the minimum-benefit condition despite passing matched retention checks. Seed17also fails the stricter directional gate. Both candidates worsen development pitch CE relative to their own v203parents, so they fail parent retention independently of the stricter criterion. Retaining legitimate-repeat prediction is still weak and inconsistent.

## Post-training real-prefix tracing

A separate diagnostic uses12actual four-note Grieg prefixes per run, retaining their original rhythm and bar position at input, then generates24raw model events with freely predicted pitch and timing. It logs each predicted event, the last four observed pitches, and the ordinal recorded-source counterpart. After branching, the recorded source is not a unique correct continuation and is not necessarily time-aligned; first disagreement is not a label of aesthetic failure or a fabricated training target. These traces do not alter acceptance or select checkpoints.

All12cases complete in each run. Direction12cases fall from10to4for seed17and4to0for seed29, with no same4or alternating8cases. This is a useful descriptive signal on additional prefixes of an already reused development work, not independent proof of musical improvement. It does not override fixed-gate and parent-retention failures.

## Verification and preservation

Sixteen relevant model, runtime-batching and gate tests pass. They cover causal/transposition-invariant features, variable-history boundaries, gradient equivalence, incremental/full-history correctness and equal parameter counts. Archive restoration reproduces every frozen sketch and full-source score; verifies protocol/reference/parent/checkpoint hashes, every optimizer counter at512, positive logged gradients, matching sampling generator states, exact initial parent sketch behavior, and independently recomputed gates. There are2,048actual optimizer updates across four runs; activity is not effectiveness.

`research-archives/studio-contour-v204/recoverable-v204.tar.gz` preserves all four final model/optimizer/generator states, both original parents and the frozen protocol. Combined/per-run/source-audit/real-prefix/verification reports and reproducible code are retained. The archive contains no corpus or user music. Completed-run guards report zero new updates. The separate accompaniment model is neither trained nor validated by this trial.
