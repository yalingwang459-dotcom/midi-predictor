# Corrected terminal prevalence versus balanced END learning v117

## Decision

Four512update runs completed (2048new optimizer updates): balanced/natural class mass, seeds17/29. **No musicality or deployment approval.** Under this fixed configuration, natural-mass models emit no ENDdecisions in the evaluated source/terminal/rollout sets, recognize0/26TRAINand0/6reserved endings per seed, and retain8/60same24reserved rollout failures. Balanced models recognize26/26TRAINendings but stop58/60reserved trajectories early, emit8/60empty suggestions, and preserve32attack completion in only17/60cases. Reducing the number of notes is not a repetition solution.

This closes the tested class-weight/ENDbranch as a principal fix for melodic repetition. It does not prove no learned ending model could work with other data, initialization, budget or representation; nor that the natural objective learned nothing: ENDlogits/parameters receive512updates and terminal CE declines, even though ENDnever wins argmax. Do not continue tuning ENDweights or inference thresholds on these regression outcomes as if that were learning musical phrase development.

## Controlled protocol

- Same corrected v116pool:11278real source positions,26genuine whole-line endings,11252actual continuations,832near-ending continuation contexts, four already-TRAINsource families. Study29DaCapo remains excluded from all ENDsupervision. Its existing main-note replay pairs remain unchanged; no silent source rewrite. Six v112terminal examples remain reserved; all old/v112heldout works stay outside optimization. The source manifest is transitively bound through the v116preparation hash; the v115manifest is used only for its reserved endpoints, never its superseded24positive labels.
- Both arms copy identical v106expanded final512core tensors and identical fresh ENDweights0/bias[4,-4]. Fresh independent AdamW lr.001, decay.01, global clip1. Original29675core parameters plus98ENDparameters =29773. Initial validation decisions and three archived raw96trajectories per parent match exactly before optimization (summed NLLfloat tolerance1e-5).
- Common512note batches, source stream512..1024,128examples each(64old+64horn). Separately, common128negative ENDexamples sampled uniformly through shuffled complete passes of the11252negative pool, seed+117000; common16positive examples through shuffled passes of26positive rows, seed+217000. All batches/schedules are identical between arms. Repeated positive exposures are not new independent pieces.
- Original note loss is pitchCE+.3roleCE+.3durationCE+.3waitCE. Add.3times `((1-p)*mean_CONTINUE_CE+p*mean_END_CE)`. Balancedp=.5; naturalp=26/11278=.002305373293137081. Stratification plus empirical weights estimates the mean over this selected pool, despite oversampling positives to estimate their mean. This is not universal musical/user prevalence or proof of probability calibration. Tests compare the estimator and gradients to direct empirical CE and verify positive duplication does not change class mass.
- Only the declared class mass differs. Changes to shared gradients and total clipping are part of this objective-package comparison; do not attribute every change solely to inference decision bias. No returned-note repair, frequency correction, threshold tuning, repetition ban, source retrieval or resampling. Original four-head pitch decoder and physical MIDIbounds remain unchanged. Every final core is tested both with ENDdisabled and enabled, retaining every empty/short trajectory.

## Classification and source agreement: every final model

| Seed/arm | TRAINend recall | Reserved end recall | False END:old continuation | False END:reserved continuation | False END:TRAINnear-ending continuation | Reserved pitch top1 |
|---|---:|---:|---:|---:|---:|---:|
| 17/balanced | 26/26 | 3/6 | 73/1673 | 258/1927 | 95/832 | 28.70% |
| 17/natural | 0/26 | 0/6 | 0/1673 | 0/1927 | 0/832 | 29.58% |
| 29/balanced | 26/26 | 2/6 | 137/1673 | 127/1927 | 121/832 | 29.27% |
| 29/natural | 0/26 | 0/6 | 0/1673 | 0/1927 | 0/832 | 29.42% |

Natural models have no false-ENDdecisions here but also recognize none of the real endings, including TRAIN. Do not report their zero false-stop rate as successful endpoint learning. Balanced TRAINrecall does not establish generalization: reserved recall3/6and2/6coexists with73/1673and137/1673old false stops, and258/1927and127/1927reserved false stops. These are agreement with written continuation/end targets, not proof that every shorter generated composition is musically invalid.

## Every reserved96continuation

| Seed/arm | END enabled | same24 | Persistent cycles | ENDstops | Empty | At least32notes | Full96notes |
|---|---|---:|---:|---:|---:|---:|---:|
| 17/balanced | False | 4/30 | 7/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 17/balanced | True | 2/30 | 2/30 | 28/30 | 5/30 | 12/30 | 2/30 |
| 17/natural | False | 4/30 | 6/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 17/natural | True | 4/30 | 6/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 29/balanced | False | 4/30 | 16/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 29/balanced | True | 2/30 | 3/30 | 30/30 | 3/30 | 5/30 | 0/30 |
| 29/natural | False | 4/30 | 14/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 29/natural | True | 4/30 | 14/30 | 0/30 | 0/30 | 30/30 | 30/30 |

Two seeds each reuse the same30overlapping prefixes;60trajectories are not60independent pieces. Natural enabled/disabled decisions are identical in these cases. Balanced raw cores still have8/60same24failures; enabling ENDreduces it to4/60while losing43/60of32note completion cases. Its23/60raw persistent cycles become5/60after extensive stopping, which is not a quality gain under shortened exposure. Natural raw cycles total20/60and same24remains8/60. All old21prefix-per-seed96results and32horizon slices/direct replays are retained in reports. No UNKNOWN timing stops occurred.

The reused old/v112groups are regression sets, not untouched validation. v116source melodies were already in parent TRAIN; classification on their terminal/near-ending rows is a data-fitting audit. Reserved source pitch agreement is with one written continuation, not all valid music. Duet/accompanied-source origins, narrow styles, correlated contexts and no human listening prevent standalone/classical/cross-style quality certification. No full-request MacBook500mslatency certification was performed; inference architecture remains compact.

## Verification and preservation

458unit tests pass. Independent verification checks the empirical mass, corrected pool, disjoint TRAIN/heldout works, identical paired initial tensors, all four note/negative/positive schedules, all512optimizer counters for every parameter, checkpoint-to-weight equality, original29773parameter model shape, source metrics, ENDrecalls and near-ending false decisions.48cold96replays,24additional32replays and12matches to the original ENDdisabled decoder pass. Full weights plus optimizer/RNGresume archives, initial models, dependency freeze and test output are preserved. No installed Studio/config changes, no installer, no daily background job.

## Next research gate

Park ENDclass-weight tuning as the principal repetition solution. Natural prevalence prevents these false stops by a decision that never ends; balanced weighting stops prematurely. Neither improves musical next-note development. Return to source-grounded melodic structure and broader complete-line learning/diagnostics with grouped data and human musical references, reviewing previous failed objectives before proposing a new one. Do not recycle v113future2/4/8supervision, v107history readout or v111width expansion as untested ideas, or invent phrase/harmony-quality labels. Preserve legitimate repeats, useful completion coverage, both seeds and independent evaluation groups. Actual endpoint/form defects remain tracked as data issues, not a substitute for learning melodic motion.
