# Stable one-note distribution proposal — engineering candidate only

v72 fixes weights and confirms a greedy-loop contribution in the current model; it does not repair learned musical quality. Turn the exact-distribution probe into a research one-note function, keeping the same source weights unchanged. No app/HTTP/native integration or new training is performed.

Given the observed notes and timing, hash their canonical JSON with an explicit decoder version and fixed experiment seed; use a LOCAL Torch generator. Select one pitch and event fields from their original categorical distributions at temperature1. No topk/topp/temperature change, pitch exclusion, repeat ceiling, rank penalty, note retuning, artist/style routing or outcome retry. Duration/rest domains match the earlier legal event codec. Return original pitch probabilities and top5evidence; do not label a sampled note as the maximum-probability note.

Repeated requests without edits return the same suggestion and do not advance a hidden stream. Undo restores the same prior suggestion. Accepting a note or manual edits changes the observed-prefix seed; full-prefix hashing does NOT mean the neural model reads more than its64-note input. Local RNG avoids changes from unrelated application randomness. This is standard distributional inference with deterministic replay, not a claim of weights-only repair or a guarantee against repetition. Legitimate repetitions remain possible.

Fix old43contexts,96steps and all seeds0/1/2 before verification. Check each repeated first/last request, legal events, exact same-pitch and transposed long cycles, and unchanged source weight hash. Report all seeds; no selection of good samples. Linux warm-function timings exclude app,HTTP,rendering and model initialization and do not certify Mac500ms. A passing engineering check cannot authorize installation or claim musicality. No new audition is issued by this step.

## Verification

All129fixed trajectories (43contexts x3seeds,96suggestions each) have0same24 and0long exact cycles. This is a different deterministic random-stream construction from v72 and is reported separately. Repeated first/last requests match exactly, file hash unchanged. Eight targeted tests verify stable queries, undo, original probability draws, no repeat prohibition, legal event domains, no input/logit mutation, local RNG isolation and malformed requests. Full Python suite326passes. Linux warm function median2.78ms/P953.55ms; not a Mac or complete product benchmark.

No app integration is performed. The separatev74source-reference task calibrates music quality from real context and does not claim this engineering verification qualifies the candidate as an upgrade. Same source weights and independent event heads remain; learned phrase structure is not established.
