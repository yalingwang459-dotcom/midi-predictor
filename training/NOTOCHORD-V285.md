# v285 observed native pitch failure probabilities

2026-11-25. Diagnostic only, zero optimizer updates, no Studio change.

Reexecute every frozen v282 trajectory incrementally with original per-trajectory RNG. All 1,824 native onset/offset pairs must match exactly. An observational wrapper computes the pitch projection and native support/top-p/quantile probability transforms before delegating unchanged to native sampling. No RNG draws, rerolls, pitch edits or repeat penalties added. Probabilities are conditional on the native sampled velocity/time and fixed piano, not unconditional complete-note probabilities.

Across these historical fixtures and self-generated continuations, 74 decisions follow at least three same-pitch notes (including observed prefix notes). Of these 28 continue the previous pitch, 46 exit; previous pitch is top1 on 54 decisions. This is a descriptive conditioning on generated histories, not a controlled causal comparison or musical acceptance gate. Mean previous-pitch probability ~40.43%.

In the nine-F4 synthetic failure (case10, stream29), generated steps4–11 (zero-based) repeat F4 with previous-pitch probabilities about .669, .434, .724, .682, .804, .570, .850, .789, always rank1. At step12 it exits to pitch68 despite F4 still having ~.866 probability. Thus this failure is not merely an unlikely draw repeatedly selecting a low-probability pitch; the model's conditional preference supports the repetition. This does not prove a single architectural/data cause. Top1-only decoding would not remove this particular local preference either; forcing exits would be an inference intervention, not learned improvement.

Evidence includes source protocol/trace hashes and all 1,824 decision records with chosen/previous probabilities, ranks, entropy and top8 pitches. No new music-quality or cross-style success claim. Two-pitch loops remain in original traces; this stage does not separately identify their cause.

Next learning experiment should use legitimate repeated-note extensions AND exits with work-disjoint validation, preserve rhythm tasks and compare raw continuation outcomes against this frozen baseline. Never relabel all repeats as wrong or announce more updates as an improvement without those comparisons. Checkpoint/corpus rights for fine tuning remain unresolved; no fine tuning executed here.
