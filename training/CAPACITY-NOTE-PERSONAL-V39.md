# Matched encoder-width pilot v39

Protocol fixed before results: test whether a wider fully trainable encoder improves learning rather than revisiting suffix mixture or runtime repeat rules. Personal noncommercial research; no Studio update/installer.

Common80-dimensional note/timing input embeddings copied from each seed's v35absolute-final checkpoint; BOTH predictors have NEW encoders/output heads, all input and other weights trainable. This is not full-pretrained continuation, nor fully from scratch (inputs transferred). Shared learned80->width bridge in both; width80initial identity, width160norm-preserving duplicate. Positional vector norms normalized to avoid simply doubling their norm relative to projected inputs. Width80/160,2encoder layers,head dimension20(4/8heads),FF3width,absolute128pitchhead plus unchanged event heads. Parameters308,450and835,490. Width changes attention head count, frequency basis and representation capacity; no claim that a difference uniquely proves one cause.

Three seeds42/43/44,matched12epochs104updates per width,96balanced32/style source rows,full64-note context, sourceCEpitch+.25eventheads,AdamW3e-4cosine->3e-5,clip1,same TRAIN sampler.12epoch pilot has equal update/example budget,not equal training FLOPs or proof of optimum convergence; no epoch/dose/seed picked on test outcomes. Dataset/source rights from v29 preserved. No short-history augmentation,teacher/preference/repetition losses,output guard or sampling correction. Keep v35reference metrics alongside fresh-encoder arms so a less repetitive but poorly learned model is not mistaken for progress.

Select original validation macro pitchNLL includingepoch0. Retain final separately, native1validation, all8reused24-event raw tests with touching same-pitch and alternating runs. Source-match/structure are not human quality labels, these tests are not fresh generalization evidence. Require both predictive retention and raw behavior evidence before any future promotion. Measure selected-model batch1forward on single-thread cloudCPU with fixed64-note prebuilt tensor,10warmups/100samples; report as forward-only,not Mac/GUI/API/audio or end-to-end500ms certification. Parameter count is not total process memory.

Status: completed; no promotion.259tests passed before start. No native app/runtime API changes. Files capacity_note_model.py,train-capacity-note.py; additional merge/integrity scripts will retain every seed and checkpoint type.


Additional rollout audit declared while training is in progress and before final model reports: one context per validation song_id, choose context>=20by source-target hash (fallback longest). Keep all validation works, no generated-quality filtering. Compare parent and BOTHselected/final width models on these24-event raw continuations. This broadens the structural audit beyond8old test prompts, but uses the same validation works already used for source-NLL selection, not a fresh independent holdout. Record composition IDs and source positions; >=8same/alternating run counts are descriptive flags, not musicality labels or a deployment rule. This audit will not change checkpoint selection or pick a seed/dose.


## Completed results

All6models completed12epochs x104updates=7,488updates,718,848main-source row draws (not unique examples). Each width/seed draws39,936examples per repertoire, all trainable with finite logged losses. Selected epochs: width80=12/12/12; width160=12/11/12. Final weights retained separately, including seed43's unselected epoch12.

| Model / version | Macro test source pitch match | Macro validation pitch NLL | Native1source match | Native1repeat top1 | Worst fixed8same / alternating |
|---|---:|---:|---:|---:|---|
| Width80selected/final |28.5435%|2.3091|16.4474%|61.1842%|24/20|
| Width160selected |30.8084%|2.1911|16.0088%|61.6228%|24/24|
| Width160final |30.8787%|2.1922|15.5702%|61.6228%|24/24|

Width160selected exceeds width80selected by2.2648percentage points, with positive paired source-match deltas for all3seeds. v35reference mean source match29.8073%; wide selected exceeds it1.0011points, narrow is below it. The old reference has different accumulated encoder training; reference is context, not the paired width intervention. This budget gives evidence of wider-model source-prediction benefit, not optimum-convergence proof or a unique cause of collapse.

No loop fix: wide seed42pop:256generates24touching identical notes; wide seed43pop:256andpop:428generate23. Wide seed42/44folk:30andseed43quartet:7070781generate24touching alternating attacks. Native1top1repeat behavior is not improved; source-repeat baseline remains12.5%on152validation rows/30works, while top1repeat61.62%is a prediction frequency, not a calibrated probability or quality score. Do not infer better musicality from the2.26point match gain.

## Broader validation structural audit

Source-selected suite has30validation song_ids from24composition IDs,onecontext/work. All3seeds reuse these contexts, so90seed/work cases are not90independent works. It is the SAMEvalidation partition used for NLLselection,not an independent fresh test. Hash-selected contexts and source target positions retained.

| Model/version | >=8touching same-pitch cases /90 | >=8touching alternating cases /90 | Worst same / alternating |
|---|---:|---:|---|
| v35reference |8|16|24/24|
| Width80selected/final |21|21|24/24|
| Width160selected |17|18|23/24|
| Width160final |12|20|23/24|

These flags are descriptive and do not define every repeated passage as unmusical; legitimate repetitions/ornaments exist. The known fixed-example long-loop failures independently prevent declaring a fix. Wider selected models flag fewer long repeated cases than the matched narrow models, but more same-pitch cases than the old reference. Final-versus-selected variation and repertoire-specific counts are retained in the JSON; no seed/epoch is chosen post-test to hide regressions.

## Compute, verification and decision

After all training processes finished, serial single-thread cloudCPU batch1forward benchmarks (10warmups/100samples,prebuilt64-note tensor) have P95width80=1.200–1.234ms,width160=2.229–2.298ms across seeds. These exclude feature construction,HTTP/UI/audio and cold load; not Mac performance measurements or end-to-end500ms certification. Parameters alone do not specify process RAM. Earlier during-training timings retained separately and not treated as the serial comparison.

259Python tests passed, including4new width-model invariance/gradient tests: padding cannot change valid outputs, all/only128MIDI pitches remain legal, shared input embeddings copy strictly while encoders/bridge remain trainable, projection and position-vector norms match, invalid widths/empty contexts rejected. Training and merge scripts compile and execute. Merge checks data hashes, all6source sampling budgets, finite training logs,strict selected/final checkpoint loading and records checkpoint SHA256. Both checkpoint types,allseeds,reference and complete raw timings retained.

Decision: retain the source-prediction capacity result for future research, reject this pilot as a complete musical-continuation or same-pitch fix. No source-independent quality/listening validation, commercial clearance,low-endMac certification or promotion. No installed weights,Studio backend/runtime,installer or daily scheduler changed. Do not assume more width alone will resolve self-fed degeneration; any follow-up requires a separate hypothesis and matched protocol. Report training/reports/capacity-note-personal-v39-evaluation.json includes all source/initial hashes,curves,old and expanded raw audits,style breakdowns and CPU timing scopes. Weights remain ignored under training/runs/capacity-note-personal-v39.
