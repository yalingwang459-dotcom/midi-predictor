# v123: source-fed continuation, turning and repeat-exit learning

This is a read-only audit, not training or a repetition fix. All four fixed v121 models and both seeds are retained. Installed Studio, its model and configuration are unchanged. No validation or reserved source row is consumed here; the entire Boismortier Op40 collection remains untouched.

## Protocol and scope

Before model inference, `learned-motion-v123-protocol.json` fixes all21933 positions in the TRAIN union:5984old,11416horn,4533complete-line. Old/horn were consumed by both v121 arms. Complete-line rows were consumed only by expanded; their control-arm scores are source-candidate transfer, not control training fit. Thresholds are the fixed observed step-tail lengths2/4/8/16intervals and equal-pitch tail lengths2/3/4/8/16attacks. These nested overlapping subsets are diagnostic strata, never inference thresholds or independent pieces.

Only actual observed source events, adjacent intervals, register and actual observed clock enter the model. Genuine next-target deltas are labels after inference. Direction classes partition relative pitch outputs into same pitch, opposite sign, same-direction one/two semitones and larger same-direction intervals. Equal-tail classes are repeat versus all exits. The original physical-MIDI-masked pitch argmax is unchanged. Group probability sums and their largest group are recorded strictly as diagnostics; they are not an alternate decoder, runtime calibration or musicality score. One/two semitones do not specify diatonic spelling or harmony.

## A failure already present on source contexts

In old TRAIN,141positions have at least3equal observed attacks. The source's next attack repeats in70 and exits in71. Thus the two categorical outcomes are almost balanced in this stratum, although exit pitches are distributed among many individual pitch classes.

| Seed/arm | Real exits recognized /71 | Real repeats recognized /70 | Predicted repeat positions /141 |
| --- | ---: | ---: | ---: |
| 17/control | 2 | 70 | 139 |
| 17/expanded | 2 | 70 | 139 |
| 29/control | 5 | 67 | 133 |
| 29/expanded | 5 | 67 | 133 |

These are source-position counts, not141independent melodies. The models retain genuine repeats but severely miss source exits even when given the genuine preceding music. The v122 free-continuation failure therefore cannot be attributed solely to accumulated generated-context errors. This does not prove one unique optimizer, representation or architecture cause, or that every source's next pitch is the only musically valid continuation.

The additional exact-input audit uses the actual float32 nine-feature sequence, sequence length and integer physical anchor, **excluding work/line metadata that the model never receives**. Two independent serializations agree on all21933inputs. The union has20661distinct inputs,13conflicting next-pitch groups/38positions, and one mixed repeat/exit group. None of the71old3-tail source exits shares its exact input with a repeat-labeled target. The69/66missed exits cannot be excused as such contradictory repeat/exit labels. Different genuine successors elsewhere are retained; they are not corrupt source notes.

## Directional continuation is not consistently learned either

For complete-line source contexts with at least8same-direction one/two-semitone intervals,17positions contain7step-continuations and10opposite-direction targets. Opposite-direction targets recognized by the raw pitch mode are2/10,6/10,0/10,0/10 for17control,17expanded,29control,29expanded respectively. These small, correlated subsets do not establish generalization or seed-independent improvement. In particular, seed29expanded still predicts continued small steps in all10actual turning positions on this already-consumed cohort.

All cohort/threshold confusion matrices and every source mode are preserved, including other directions, larger intervals and same pitches. No successful source interval or preferred seed was selected for model promotion.

## Probability mass is different from a single best pitch

The complete-line pool has only6positions with at least3equal pitches, all exiting next. In17expanded the mean total exit probability is84.18%, and all6have exit as the largest probability group, yet the single highest-probability pitch still repeats in4/6. Probability can be spread among many nonrepeat pitches while one repeat pitch wins argmax. This is a mathematical distinction, not proof that the probability vector is calibrated or that a group-first decoder is correct.

Indeed, for the horn3-tail stratum, actual source targets repeat65/102times. The largest probability group is repeat only8/102 for17expanded and11/102 for29expanded. Blindly choosing exit whenever its summed probability wins would erase many legitimate repeats. No such decoder was implemented. The task requires context-specific discrimination and useful individual next-pitch ranking while preserving source repeats, not merely lowering the repeat logit or imposing a run limit.

## Verification and preservation

475 training tests pass. Independent cold verification uses256-position batches, rather than the audit's128, and reconstructs all87732source-context pitch predictions and group probabilities across the four models; maximum probability-group difference is0. It independently reconstructs source motion states and all cohort/category confusion counts. Model hashes remain unchanged. The exact-input audit independently compares struct serialization with float32 tensor bytes. No optimizer steps occurred.

The full source-fed audit is stored losslessly as `training/research-archives/learned-motion-v123/source-fed-audit.json.gz`; its uncompressed SHA is in the compact audit report. This avoids committing a much larger duplicated text listing. The original uncompressed listing is retained in ignored run evidence. Source references/rights remain inherited from v106/v119/v120; these research results grant no commercial or musicality approval. No raw model revision is installed.

## Next learning gate and prior-art review

The next diagnostic should test whether the existing small core can fit this genuine, unambiguous source repeat/exit subset while retaining its70legitimate repeats. It must be explicitly labeled a TRAIN-only fit-capability/optimization control, not a general music model or proof of musical improvement. If attempted, freeze both seeds, budget and all checkpoints first, report exact source-pitch accuracy alongside repeat/exit recognition, and preserve failures. Do not replace the old common experimental parent with a rejected checkpoint in an unrelated matched generalization trial.

This is distinct from claiming that another repeat penalty or calibrated gate is a new solution. Historical v18 already added true-source exit unlikelihood; v22 already trained a frozen-base repeat/change gate with explicit observed repeat-state features. Both retain their historical limitations. v107history readout, v111width and v113future-attack objectives have also been tried. Review those results before proposing a production learning change. No new class weighting, oversampling, grouped decoding or hard-coded turning point is justified solely by these reused diagnostics.
