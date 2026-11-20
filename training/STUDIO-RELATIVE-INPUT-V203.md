# v203 absolute versus relative MIDI input, 2026-11-20

Both relative-input seeds fail the unchanged technical acceptance gates. Absence of alternating-note loops on the fixed sketch roster is not a musical improvement when a different degeneration and retention losses appear. No Studio installer, runtime model pin or accompaniment model is changed.

## Matched experiment

The protocol was written before optimization. Both arms cold-start from identical state tensors per seed (17 and 29), with 31,677 parameters each: a48unit GRU,256x16pitch embedding and unchanged five prediction heads. Absolute input uses MIDI pitches0..127; relative input uses the preceding signed semitone interval+127, with token255for an unknown first interval. Repeated notes remain ordinary interval0 targets, not forbidden events. Timing, meter, visible duration and the runtime encoder are unchanged. The relative model intentionally loses absolute-register information, including for a one-note context; this is a design limitation, not a claim that one note determines key or musical intent.

Each arm receives1,024fresh AdamW updates at0.001, clip1,60queries balanced across five works per update. Source IDs, observed runtime suffix lengths and random-generator states match the previous v201 schedule. Source positions come from the same6,049position TRAIN pool; Grieg's119development positions never enter optimization. No augmentation, generated-history ground truth, output correction, forced turning point, repeat cap or reranking is added. Exact final checkpoints are used without seed/checkpoint selection.

Relative tokenization is causal: the incoming-interval-known feature resets every batch history boundary. Tests establish output and gradient agreement between batched and independent runtime calls, incremental/full-cache agreement, transposition invariance, no dependence on future source pitches, and equal parameter counts. Unknown initial intervals are distinguished from real repeated pitches. This is an input-representation experiment, not a claim about music quality or low-end Mac latency.

Both relative seeds must pass all existing gates against their matched absolute final AND the prior v198control48 final. Historically reused sketch/development checks are not blind or cross-style/listening acceptance. The absolute cold-start controls are experiments rather than replacements for the previously installed model.

## Results

| Measurement | Absolute17 | Relative17 | Absolute29 | Relative29 |
| --- | ---: | ---: | ---: | ---: |
| TRAIN full-history pitch accuracy |27.81%|30.85%|28.73%|31.21%|
| TRAIN genuine-repeat accuracy |1.45%|6.52%|2.17%|0.00%|
| Development3/4-note pitch accuracy |23.53%|21.01%|24.37%|20.17%|
| Development3/4-note pitch CE |2.8527|2.9102|2.7727|2.7492|
| Eight-note alternating sketch cases |5|0|0|0|
| Twelve same-direction interval cases |0|9|0|1|

All12sketches complete24acceptances per run; no four-identical or eight-identical sequences occur in this roster. Relative17 resolves five alternating cases but introduces nine cases with long same-direction motion. Relative29 also introduces a same-direction case and fails legitimate-repeat retention. Both relative seeds lose development pitch and onset retention. Consequently neither passes either full gate comparison. The directional diagnostic is not a universal composition prohibition, but newly mechanical motion in these probes prevents claiming the user's musicality problem is solved.

## Independent verification and preservation

Seventeen relevant model/batching/gate tests pass. Independent archive restoration reproduces every sketch continuation and full-source score, verifies checkpoint/protocol/reference hashes, all optimizer counters at1,024, positive logged gradients, identical initial state tensors, matched source-generator states and independently recomputed gates. There are4,096actual optimizer updates across four runs; that is activity, not effectiveness.

`research-archives/studio-relative-v203/recoverable-v203.tar.gz` retains all four complete final model/optimizer/generator states and the frozen protocol. Per-run/combined/verification JSON and model/training/verification code are preserved. The archive contains no corpus or user music. Completed-run guards prevent repeated invocation being counted as new training.

The evidence rejects simply substituting interval inputs as the fix. Future trials must evaluate longer melodic development and legitimate repetition together, rather than accepting a shift from an alternating loop to a mechanical scale as progress. These results do not train or validate the separate multitrack accompaniment model.
