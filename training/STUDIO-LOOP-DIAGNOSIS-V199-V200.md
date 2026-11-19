# Loop diagnosis and learning sanity check, 2026-11-19

Neither experiment establishes effective musical improvement. No Studio source, model pin, accompaniment model or installer is changed.

## v199: isolate pitch learning from generated timing

Read-only audit of both v198 arms and both seeds, with exact parent hashes. All 6,049 TRAIN positions and the historically reused 119-position Grieg development line are queried using at most four genuinely observed MIDI notes. Train next-pitch argmax accuracy ranges from 22.53% to 23.81%; development accuracy ranges from 15.13% to 24.37%. These numbers describe recorded-next-note prediction, not how many acceptable alternative compositions exist.

There are 138 genuine next-note repeats in TRAIN. The four models predict the zero interval on only 2 or 23 positions respectively. This is a prediction-frequency measurement, not repeat accuracy. Training already has weak legitimate-repeat representation; a blanket ban would not remedy learning. There are 82 source contexts ending in ABAB. Recorded next notes after those contexts vary; the audit retains their exact interval distributions and model outputs rather than labelling every repetition as wrong.

Twelve fixed source prefixes each receive 24 pitch-only predictions, while onset, duration and velocity are copied from the actual subsequent source events. This oracle timing is unavailable in ordinary generation and is used only to isolate a failure mechanism. Two seeds/arms still generate eight-note alternating patterns: case counts are 2, 0, 2, 1 for control17, control29, grown17, grown29. Therefore model-generated timing is not necessary for some observed loops. This does not establish the sole cause, reproduce the user's exact incident, or prove that all repeated patterns are musically invalid.

The per-step traces also store top interval probabilities and a paired prediction from restored real source pitches with the same timing/history extent. Generated pitches are never relabelled as having a unique correct continuation or included in training.

## v200: can the unchanged learning path memorize a tiny real batch?

A protocol was written before optimization: two fixed TRAIN positions per line, 16 queries total, four observed notes per query; the 48-unit v198 control parents for seeds 17 and 29; fresh AdamW, learning rate 0.003, 256 updates each; unchanged five-head supervised loss. The criterion is all 16 next-pitch argmax targets correct for both seeds at the fixed final update. No held-out positions or artificial generated-history targets enter optimization.

Seed 17 improves from 6/16 to 16/16 and seed 29 from 5/16 to 16/16 on those same TRAIN queries. Final combined loss is approximately 0.00445 and 0.00365. All optimizer step counters were checked at 256. This demonstrates that this path can memorize this batch, including its one genuine repeated-note target; it does not prove absence of every pipeline bug, adequate corpus fit, generalization, loop resolution or musicality. The larger learning rate is not independently shown to improve generalization and must not be promoted on this result.

## Preservation and implication

The v199 report includes all traces and teacher-context distributions. The v200 protocol/report include exact samples, parent hashes and initial/final predictions. `research-archives/studio-learning-v200/recoverable-v200.tar.gz` retains both final model/optimizer checkpoints and the protocol. These weights are deliberately overfit diagnostic artifacts, not candidates for Studio.

The evidence supports investigating adequate corpus learning and independent work-level evaluation before another release trial. It does not justify merely increasing update counts, collecting unlicensed material, claiming cross-style competence, or applying hidden repeat corrections. Existing pilot release gates remain in force.
