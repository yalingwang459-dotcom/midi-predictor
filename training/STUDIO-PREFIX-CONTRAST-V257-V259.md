# Natural prefix effects and source-contrast training, 2026-11-24

Research only. Some TRAIN-only conditional behavior improves, but raw continuation and retained development checks still fail. No Studio/backend change, installer, promotion or scheduled background job.

## v257: hold the last four actual inputs fixed

From all genuine repeated-note contexts in the previously TRAIN-exposed horn collection, select54with16observed notes. Group within the same study by identical last4executed input vectors, including known timing/phase, current-duration mask/visible duration and the experimental run cue. Enumerate every opposite source outcome: actual next repeat versus actual next change. Exclude the one pair with identical or rounded6-identical full16inputs. This leaves66correlated pairs from study40. Earlier12inputs differ while final4inputs are exactly equal in all four frozen v255models. No context or successor was fabricated, spliced, transposed, chosen by output quality or marked universally musically wrong.

The common-tail construction is based on the source and actual inputs, not response ranking. Different responses here are effects of the earlier inputs under these fixed networks. These are **not66independent works/listener preferences**. They cannot diagnose every historical loop, prove semantic musical memory or establish a universal correct continuation.

| Frozen model | Source-repeat probability ordered correctly /66 | Both source binary modes correct /66 | Median P(repeat at continue)-P(repeat at exit) |
|---|---:|---:|---:|
|Zero cue17|44|24|0.02577|
|Run cue17|44|24|0.02529|
|Zero cue29|38|0|0.01844|
|Run cue29|38|0|0.01799|

All66pairs have a nonzero response contrast above1e-6in every model. The networks do use earlier context in this assay; “only reads the last note/four notes” is not supported. But22/28pairs have the wrong source ordering by seed, and probability differences do not reliably change modal decisions. Median prefix-hidden distance remaining after4common events is about0.115–0.140. That contraction is descriptive, not itself an error or proof of the sole cause of looping.

Independent verification reconstructs all54actual source prefixes, complete66pair roster,216native/stepwise context queries and264pair effects. Max probability error2.39e-7, hidden-distance error1.08e-6. Native modes agree. No optimization in this audit.

## v258: same source exposure, additional context comparison only

Both seeds start from their v255zero-cue final weights. Both arms use the same ordinary relative-input GRU, shapes, source data/vocab, fresh AdamW0.001clip1,256updates, fixedfinal/no chosen checkpoint. Total1024new optimizer updates. No new run feature, output cap, forced turn, source retrieval or alternate decoder.

Every update has64real source queries:60from the existing mixture/replay sampler and4from two uniformly drawn source pairs (each contributes its own true exit and true continued-repeat history/label). Both arms use the exact same base and pair draws. The paired source queries always have16visible notes and are real original prefixes; no source notes are reassigned to an edited history. All66pairs are included, including those the parent already orders correctly. They are sampled with replacement, so high-degree contexts receive more exposure; this is not a work-uniform independent set. All66are seen in512pair draws perrun.

`source_ce` learns ordinary five-head source CE on all64queries. `paired_contrast` adds0.1mean softplus(repeat_logodds_exit-repeat_logodds_continue) on the two real pairs. Repeat logodds is repeat logit minus logsumexp of all254changed-pitch logits. It encourages a source-specific conditioning distinction without assigning a fabricated changed pitch or suppressing repeats at inference. This comparison expresses the two observed source outcomes, not a human judgment that other music would be invalid. Both models retain identical actual source labels and timing targets.

Both arms process16384supervised queries perrun. Across four runs,468base-replay repetition exposures plus4096matched-pair exposures =4564repetition-context sample exposures, not4564unique examples. Final model/optimizer/RNG/extra pair-generator states and parents are archived.

This source-contrast family must not be presented as an entirely new cure: historical v18source unlikelihood and v32/v35trajectory contrast/margin also changed source/proxy behavior without robust free-generation recovery. This trial uses two genuine matched source prefixes rather than fabricated generated-history source successors, but the broader ranking-versus-generation limitation remains.

## v259: source change improves, continuation remains unqualified

All62true repeated-note contexts (including contexts not in the pair roster), all66pair comparisons and same three F5prefixes1/4/12with24rawgreedy outputs are evaluated for all four final models. These are reused TRAIN/probe diagnostics, not independent generalization or listening tests.

| Actual next source outcome | CE17 | Contrast17 | CE29 | Contrast29 |
|---|---:|---:|---:|---:|
|Exit: still predicts same pitch /28|20|10|18|12|
|Exit: exact changed pitch /28|5|6|6|6|
|Continue: exact repeated pitch /34|30|31|32|31|
|Correct source repeat-probability ordering /66|56|65|66|66|

Aggregate wrongly staying on actual source exits drops38/56→22/56. Correct continued repeats aggregate62/68→62/68, but seed29loses one case; do not hide that loss by reporting only the aggregate. Exact changed-pitch accuracy improves only11/56→12/56: choosing to leave a repetition is not sufficient melodic prediction. The positive paired ordering count rises122/132→131/132, with larger probability contrasts. These are measurable source-conditioning improvements, not musicality acceptance.

| Legacy raw greedy12prefixes perseed | CE17 | Contrast17 | CE29 | Contrast29 |
|---|---:|---:|---:|---:|
|Complete24|12|12|12|12|
|Same8 generated|0|0|0|0|
|AB8|2|2|0|0|
|Direction12|7|5|6|6|

Both candidates fail original gates. Reused development pitch CE worsens versus matched control by0.02487/0.00767, and also worsens versus initial parent. Candidate17moves directional failures despite a smaller total, so casewise retention is not replaced with aggregate counts. Source29fails per-seed continued-repeat retention in the separate check.

F5stress exposes an additional failure: contrast17with12supplied F5notes generates24more F5notes (36visible in total); matched CE17instead has a two-pitch loop in the prefix4case. These are different failures, not a reason to promote either arm. Other seed/prefix outcomes are retained. No novel F5gold continuation was invented, and no input note or generated note was changed. Source-conditioning gains have not reliably transferred to self-fed generation.

## Verification and decision

v258 independently reconstructs every base/pair draw, real target, generator state, per-stratum/pair counts, optimizer steps and recoverable hashes, and reproduces source/development/all48legacy sketches. This is sampler/state reconstruction and score replay, not bit-for-bit replay of every optimizer update. v259 rebuilds all248source queries and12F5trajectories/288decisions, exact classes/events/flags and all66source-pair probability contrasts. Max full/cached selected-probability error2.57e-7with the existing2e-5probability tolerance; no generation decision is relaxed.

Fifteen focused loss/replay/selection/runtime tests pass. New loss tests cover source ordering, gradient direction without picking a changed pitch, normalization/additive-logit invariance, stable extreme odds and invalid row pairing. No heldout model queries, Mac hardware timing claim, listener approval, source-novelty certification or production promotion.

Decision: preserve the conditional source improvement and all regressions, reject installation. Do not call this a solved same-note issue or keep extending epochs/contrast weight on these same samples. Further research must distinguish actual source fit from self-feedback behavior and review prior unlikelihood/trajectory-margin experiments before repeating them; do not invent a favorable continuation as a teacher for a generated bad history or treat a fixed repetition ceiling as learned music.
