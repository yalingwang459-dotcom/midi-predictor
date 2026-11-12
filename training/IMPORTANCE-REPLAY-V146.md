# v145diagnosis / v146training-only source-risk weighting

Protocol fixed before final evaluation,2026-11-12. Installed Studio/backend/installer unchanged. Two NEW512-update trials from common v136initial tensors, seeds17/29, all0/256/512checkpoints. Matched controls are BOTH unweighted v144runs, not selected successful finals. No v144final is used for initialization.

v145observed all180native96trajectories and120real-source32chains without changing outputs. On v144seed17cold cases,11directional24windows start at index4(8cases)or12(3cases), all before64event context is full and all at a pitch already represented in TRAIN. Later10hit physical MIDIbounds. Unseen-register exposure is not a sufficient explanation: seed29cold7cases visit anchors outside TRAIN36..91without physical-bound failures. Original source/self ordinal positions are not matched musical time after divergence; no true source future is assigned to changed generated histories.

v145posthoc source exposure audit found P(next positive wait | current duration1quarter) rose from about15%under v140sampling to60%under v144sampling; half-quarter rose2.3%→20.9%. These are experimental sampling priors, not natural composition frequencies. Source pause predictions were concentrated after1quarter: all7true-positive detections across two seeds,16of19false positives; all82half-quarter source pause cases across two seeds were missed. This is a cue/prior association, not exclusive causal proof or a musical rest rule. The old validation has only2work groups, with46/47positive waits from one CPEBachwork. It is not cross-style acceptance.

The trial holds the entire actual v144source/context/target sequence fixed. Only multiply each training example's four-head CE by p0(row)/q(row), then take the ordinary128mean. No per-batch self-normalization, output reweighting, runtime rule or model architecture/parameter addition. All heads retain coefficients1,.3,.3,.3.

p0is the original v140experimental source mixture32old+32horn+32complete+16oldrepeat+16Purcell. qis v144retained20old+20horn+24complete+16oldrepeat+16Purcell plus16uniform positive-wait and16uniform duration-change source draws. Each contribution is divided by128and that pool's row count. Overlapping memberships add probability. Every original TRAINrow retains positive support. The full/short observation mixture is identical per stratum, so the source ratio also preserves the marginal original input/target risk in expectation. Exact fractional unit tests verify normalization, overlap and expected weighted-loss equality. Weights are fixed TRAINmetadata, not an input to inference and not desired next-note labels.

This restores the ORIGINAL EXPERIMENTAL TARGET RISK in expectation, not a known correct or natural musical distribution. Finite shuffled passes, gradient clipping, reduction rounding and Adam states mean optimizer paths do not equal v140; that is why both seeds and actual outcomes are required. More exposures may improve estimation or may merely return to the rejected flat-rhythm baseline. No success claim is made before evaluation.

Unchanged optimizer(.001AdamW/.01decay/clip1),210880parameters with180960memory trainable/29920original frozen,64event bound and raw decoder. No new source, source group admission, future input, artificial generated-history targets, cadence labels, repeat cap, forced direction/range/rest, retrieval, resampling or output scoring. Previous v118transposition, v138work balance, v139contour replay andv142loss-weight negatives remain reported.

Readout: all fixed generations32/96and15single-note starts, full coverage and same24/cycles/direction/boundary/unknown stops. Real-source1/8/64pause/category precision and recall, exact durations, original source repeats/exits. Compare both v144controls and v140risk reference; never select an earlier point or seed. No source-match/count improvement alone certifies musicality or minimum-Mac500mslatency. No background scheduler.

## Fixed endpoint: reject this tested weighting package

Both512-update trials completed,1024new optimizer updates. All0/256/512points and both seeds retained. No new optimizer updates occurred in v145diagnosis. Fixed actual sample/input schedules exactly match v144; achieved mean training weights are.9989708165and1.0010338508, not an assumption that each finite batch sums128. Weights range.0702010922to1.6and are used only during training.

| Both-seed96attack assay | v140risk reference | v144unweighted control | v146weighted |
|---|---:|---:|---:|
| Real-prefix same24 / cycles | 5 / 11 | 5 / 7 | 8 / 14 |
| Real-prefix directional / boundary | 15 / 2 | 6 / 2 | 20 / 13 |
| Real-prefix varied-duration / pause cases | 36 / 0 | 40 / 4 | 34 / 0 |
| Single-note same24 / cycles | 0 / 0 | 0 / 1 | 2 / 2 |
| Single-note directional / boundary | 0 / 0 | 11 / 10 | 15 / 8 |
| Single-note varied-duration / pause cases | 0 / 0 | 12 / 5 | 5 / 0 |

All60real-prefix and30single-note trajectories complete96without UNKNOWNstops in each arm. Flags overlap and these are reused correlated cases, not independent compositions. A reduction in cold boundary cases10→8does not compensate for other failures. No seed, earlier milestone or favorable clip is selected.

On the same47old-validation source pause positions, v146predicts0positive pauses in both seeds, versus4/3TPand10/9FPforv144. False positives vanish by also missing every true source pause. Precision is undefined (no positive predictions), **not100%**. Exact wait-length match remains0. The source annotations are one written continuation, not unique aesthetic truth, but this is no evidence of reliable pause placement.

Purcell long-tail exact exit matching falls2/1→1/0of4per seed; both legitimate repeated-pitch source labels remain2/2correct. This trial does not solve repetition, phrase development or safe register continuation. The original v140risk itself was already musically unapproved; preserving it in expectation was a hypothesis test, not a promise of a good target risk. Importance weighting changes optimizer variance/clipping as documented; no exclusive claim about the cause of all native changes is supported.

Decision: no promotion, installer, installed model change or new audition presented as a passing model. Stop treating replay quotas, scalar CEweights, importance correction or small transposition alone as an established solution. Before another optimization, define source-supported phrase/sequence learning evidence and independent work evaluation, review earlier v109/v113andother negative objectives, and distinguish dataset composition/teacher-forced ambiguity from self-fed sequence stability. Do not invent phrase labels or attach source successors to altered generated histories. No v147training/background task exists.

Verification:523unit tests pass. Independent exact-Fraction source mixtures/weights and all actual/control/retained source-input schedules/counters match; all frozen tensors unchanged. Both256→512model/optimizer/RNG halves replay exactly(512replayed updates).18real-prefix96+6native32+24synthetic96cold replays match. Conditional source validation independently checks44298target vectors and4362saved-weight decision/probability queries, including all old-validation precision/recall. All fixed summaries reproduce in a second process. No musicality or full-request minimum-Maclatency certification.
