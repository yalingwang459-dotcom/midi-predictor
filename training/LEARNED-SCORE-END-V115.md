# Verified complete-score END supervision v115

## Source-admission correction (v116)

The later raw-source/form audit found `Da Capo al Fine` in Kopprasch29, one of the24ENDtraining positives. Its printed final note is not a verified performance ending; “24verified endings” below describes the historical gate and is superseded. Preserve all historical labels/results/checkpoints as rejected research. The corrected pool excludes study29pending performance-order resolution. See `TERMINAL-CONTEXTS-V116.md`.

## Decision

Four fixed512update runs completed (2048optimizer updates), both seeds17/29. This tested learned whole-score ending, not a repetition cap. **Reject as a replacement model.** On the reused reserved30prefixes per seed, learned cores with ENDdisabled still have8/60same24failures. Enabling END lowers that count to3/60but loses32attack completion coverage from60/60to40/60and produces5/60empty suggestions. At96attacks only30/60complete. The60are two seeds on the same30correlated prefixes, not60independent pieces. Fewer attacks cannot establish improved melody generation.

## Source admission frozen before training

Source eligibility is conservative: previously verified complete horn study or whole reserved named melody/movement, explicit finalbar `|.` exactly at the end of its full main-clock music, last attack a main note. Only24of34eligible horn studies pass. Old cropped staff excerpts are not admitted as terminal positives. Missing, double and repeat ending bars are excluded rather than reinterpreted. Six complete lines in four works from two composers (Telemann/Mozart) are terminal-only reserved evaluation; no Schubert line passes this strict explicitbar gate. Fourteen lines total are excluded (10TRAIN+4reserved). All admitted/rejected identities and reasons are preserved in `terminal-supervision-v115-sources.json`.

Finalbar, terminal silence and file-end metadata are labels/evidence only. The model input ends at the final actual note, at most64observed notation events, with original adjacent interval/role/duration/register and causal meter features. It sees no later rest, finalbar flag, source ID or future pitch. Existing actual-next-attack rows are CONTINUE labels. A terminal positive means no subsequent attack in that complete written source; it does not synthesize terminal-rest durations or annotate arbitrary phrase closure.

TRAINpositive scope is one composer/collection. Preserved source rights are the original horn edition CC-BY-SA3personal research scope; no commercial/production clearance or installer is implied. Reserved source notation and labels remain permanently outside optimization.

## Matched training and decision

- Both v106expanded final512parents, seeds17/29. Identical parent core tensors, identical complete initialization per pair; ENDweights zero, bias[4,-4] to preserve initial continuation. Initial validation decisions and three archived full trajectories per seed match before optimization.
- Same512continuation batches from source stream512..1024, each64old+64hornactual-next-note examples. Each step also visits the same16positive terminal rows from shuffled complete passes, seed+115000;24unique endpoints are reused, not8192independent endings.
- Fresh AdamW lr.001, weight decay.01, gradient clip1in both arms. Original four-head loss unchanged in control. Treatment adds.3*(.5mean CONTINUEclassification CE on128continuation rows+.5mean ENDclassification CE on16terminal rows). Positive/negative balance is deliberate oversampling; probabilities are **not calibrated to natural endpoint prevalence**. Shared gradients/total clipping change in treatment, so this tests the package, not sole causation by the classifier.
- Original29675parameter core plus98ENDparameters, total29773. END is binary argmax, equivalent to comparing its two learned logits; no test-tuned threshold, terminal register lookup, repetition count or runtime repair. Control ENDhead stays untrained. Every final model is evaluated with ENDboth disabled and enabled, isolating changed-core trajectories from stopping effects.
- Source pitch head still rawargmax with original physical MIDI bounds. No role/duration/wait vocabulary change. Both seeds and all fixed finals retained; no favorable seed or endpoint selection.

## Source-fed classification and pitch agreement

| Seed/arm | Train endings recognized | Reserved endings recognized | False END on old continuation | False END on reserved continuation | Old pitch top1 | Reserved pitch top1 |
|---|---:|---:|---:|---:|---:|---:|
| 17/control | 0/24 | 0/6 | 0/1673 | 0/1927 | 25.10% | 29.53% |
| 17/learned_end | 24/24 | 3/6 | 99/1673 | 150/1927 | 25.40% | 29.16% |
| 29/control | 0/24 | 0/6 | 0/1673 | 0/1927 | 26.00% | 29.48% |
| 29/learned_end | 24/24 | 0/6 | 188/1673 | 29/1927 | 25.58% | 29.22% |

Training-ending recognition24/24in both learned arms does not establish generalization: reserved recall is3/6and0/6, while known continuing positions are incorrectly labeled END. This is a narrow-domain, rare-positive classification trial, not an aesthetic assessment. The source-fed false END measure uses genuine source history; self-fed early stopping can reflect an altered composition and is reported separately as coverage/empty suggestions rather than asserted uniquely musically wrong.

## Every reserved96rollout result

| Seed/arm | END enabled | same24 | Persistent cycles | ENDstops | Empty | At least32attacks | Full96attacks |
|---|---|---:|---:|---:|---:|---:|---:|
| 17/control | False | 4/30 | 6/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 17/control | True | 4/30 | 6/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 17/learned_end | False | 4/30 | 6/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 17/learned_end | True | 3/30 | 3/30 | 22/30 | 4/30 | 16/30 | 8/30 |
| 29/control | False | 4/30 | 13/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 29/control | True | 4/30 | 13/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 29/learned_end | False | 4/30 | 17/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| 29/learned_end | True | 0/30 | 11/30 | 8/30 | 1/30 | 24/30 | 22/30 |

The raw trained cores do not solve same24:8/60with ENDdisabled, matching the control8/60; cycles increase from19/60control to23/60trained-core disabled. Enabled cycles14/60are not comparable as quality gains without accounting for shortened/empty outputs. All cases, including zero-note suggestions, remain in denominators and archives. No UNKNOWN timing stops occurred. Old21prefix-per-seed results are also retained in the training report, never selected for promotion.

The original96trajectory is sliced to32under the same causal decoder; direct32cold replays verify this equivalence, including END decisions at the boundary. Every prefix has at least32actual source future attacks. Regenerated source top1 and ENDclassification rates are source agreement, not all valid continuation possibilities. Reused old/v112groups, overlapping prefixes, narrow domains and the duet/accompanied origin of reserved melodies prevent broad or standalone musicality claims. MacBook full-request latency and human listening were not certified.

## Independent verification

452unit tests pass, including explicit finalbar admission/rejection, exclusion of future silence from inputs, exact disabled-decoder matching and learned ENDbefore any added note. Verification independently checks source endpoint eligibility, that positives follow the last real attack in their complete TRAINsource, disjoint reserved work IDs, identical schedules, optimizer counters, full checkpoints/weights, parameter count and all source classification metrics. All four original core exports reproduce their validation metrics.48cold96replays,24additional32replays and12matches to the original disabled decoder pass exactly. Full model/optimizer/RNG checkpoints, source manifest, reports and initial weights are preserved.

## Next gate

The missing terminal target is real, but adding24same-collection positives with balanced loss does not solve musical continuation. Do not publish this model, tune a stopping threshold on these reused results, silently resample negatives until scores look better, or describe ENDstops as corrected melodies. Before another ENDtraining trial, expand independently verified complete-source ending and near-ending CONTINUEexamples across TRAINcollections, retaining original prevalence and whole-work grouping. Terminal examples must not be fabricated from excerpts or generated repeated loops. Reserve independent new groups for any future approval; keep both existing regression sets out of training. Musical phrase development remains a separate unsolved target. Installed Studio stays unchanged; no installer.
