# v174 diagnosis / v175 exact-state budget continuation

2026-11-14. Same isolated Op.50TRAIN-only sandbox as v173:851source positions/one work, no heldout/generalization/cross-style claim. No current Studio/backend change. All original v173weights, reports and raw outputs remain immutable.

## v174: separate source errors from feedback cycles

On genuine source histories, the four v173finals choose semitone steps at637/671(written) and757/602(timeline) of851positions; actual successors contain321semitone steps. All four miss all12genuine same-pitch re-attacks. Their SILENCE HEADS miss all23positive silence positions. The separate onset head may still imply a gap, so this is not proof that every onset prediction ignores silence. These defects are already present on true inputs, before self-feedback drift.

Observed source ABApatterns:192contexts,71genuine Bcontinuations and121exits to another pitch. The original score contains16overlapping8attack alternating-two-pitch windows. Therefore an alternating motif is not inherently prohibited: real extensions must remain allowed while genuine exits are learned. The audit gives each generated rollout only its INITIAL true-source successor label; no source gold is assigned to later diverged states. First cycle onsets are archived separately. Temporal/conditional association does not establish a unique causal mechanism or rule out feedback amplification.

Independent verification checks3,404true-source records, rebuilds four conditional cohorts and replays80saved-weight queries. No optimizer update in v174; no source/label changes.

## v175: test additional fitting budget

Frozen protocol resumes ALLfour v173parents at256→512, restoring model/AdamW/RNG and the same uninterrupted851position shuffled-pass schedules, labels, loss weights and gradientclip.128-step checkpoints at384/512are atomic. Four×256=1,024NEWoptimizer updates. Architecture/data/context/targets unchanged. Previous budget experiments such as v159already exist; this is a new small sandbox/corpus continuation, not a novel guaranteed remedy.

| Aggregated result | Written256→512 | Timeline256→512 |
|---|---:|---:|
| Mean same-source TRAIN pitch accuracy |36.02→47.65%|31.67→44.48%|
| Real same-pitch re-attacks retained/12, seeds17/29 |0/0→8/8|0/0→0/0|
| Positive silence detected/23, seeds17/29 |0/0→0/0|0/0→0/0|
| Raw feedback cases complete96 |20→20|20→20|
| Contains24same-pitch attacks |0→0|0→0|
| Contains8attack alternating-two-pitch cycle |20→20|19→20|
| Generated→generated overlaps |63→26|480→47|
| Generated→generated silence/onset disagreements |98→45|559→94|

Source fit and timing-conflict counts improve, but alternating cycles persist in ALL40final feedback cases. Control duration-variety cases also fall14→6/20; timeline17→18/20. These are limited mechanical checks, not listener scores. Zero same24does not demonstrate good music, and no early-stop censoring hides the remaining cycles: all40finish96.

Decision: NO_PROMOTION. Extra fitting alone has not solved the target behavior; removing duration input remains unsupported as a superior design. Recovered real repeats in the duration-bearing control are an association, not proof that duration removal is the sole cause. A next controlled hypothesis should retain causally observed duration information with explicit unknown masks rather than add pitch/loop bans or silently merge future ties. Prior replay/auxiliary/capacity/budget results must remain visible.

Verification:625unittest tests pass. All four384→512optimizer replays are bit-exact (512REPLAYupdates, not new experimental training); all40raw feedback histories and final source-fit/conditional metrics match. Initial256parent hashes and final512checkpoints verified. Completed experiment invocation does0newupdates. Reports: `two-pitch-v174*.json`, `timeline-budget-v175*.json`; complete checkpoints, raw outputs and logs in corresponding research archives. No installer, Studio update, background job, pretrained model promotion or latency/musicity certification.
