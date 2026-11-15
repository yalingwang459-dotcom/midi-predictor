# Observed attack progress readiness v190 and matched trial v191

This trial asks whether explicitly exposing the number of preceding observed attacks helps the current model, rather than increasing ABA replay and losing ordinary-source accuracy. It does not assume that absent explicit counts caused the loops. v180 already found behavioral cycles without exact persistent-cache recurrence, and v181 showed seed-dependent use of older history. Existing hidden state may represent progress implicitly. The old v119 finite-context alias audit also noted count/elapsed differences but did not establish those few aliases as the cause of widespread loops.

## Input contract and readiness

`observed_attack_progress.py` adds **one query-only scalar** `log1p(number of preceding observed attacks)` to the35existing inputs. The count is relative to the supplied context start; the first attack has cue0. Real grace attacks count; ties and silence noteheads do not create new attacks. No total source length, future event count, phrase/cadence/end label or motif-repeat counter is added. Count does not mean inferred phrase position. Rest/onset timing and meter remain separate observed inputs.

Both arms use36input/48hidden GRU. Completed-past column35 is always0. The treatment injects the cue only at the current query; control sees0. Current future tied duration31:33 stays hidden and visible first-head/tie metadata33:35 stays unchanged in both. Cached generation obtains the same count from actual supplied history plus its own appended attacks; it does not retrieve later source notes. There is no count threshold, forced turn or output patch.

v190 verifies all5265source row/attack-index mappings so query index corresponds exactly to available attacked notes. Both v187four-work step2048parents are expanded with a zero input column and zero AdamW moment columns in **both** arms, preserving old weights, moments and parameter step counters.140selected initial source/model queries across two seeds/two arms reproduce the parent argmax and initial probabilities (maxdifference0in the checks). Control new-column gradient is0; treatment gradients are nonzero under a nonvacuous logit probe. Six new tests check cache/native count agreement, future/current-total gradient isolation, control/treatment gradient behavior, tied-note counting and invalid-cache counts. Full suite656tests passes. Readiness performs0optimizerupdates and is not efficacy evidence.

## Matched optimization

Two seeds17/29×two arms×256updates=**1024new optimizer updates**, step2048→2304, with midpoint2176. Both arms start from the same pre-replay v187parents, not the degraded v189targeted finals. Both consume the **exact same v189uniform source query IDs**,16queries per work per step,64total. Normal source loss/labels, AdamW/RNG, clipping and timing vocabularies are unchanged. ABA oversampling is absent. Four complete TRAINworks/seven lines and frozen GriegOp5prospective development remain as before; historical research TRAIN reuse and all original evaluation reservations are retained. No generated-history source targets, negative loop labels, reranking, resampling or decoder repairs occur.

The count may correlate with work identity and source position or encourage memorization. More source fitting alone therefore does not establish musical progress or generalization. The variable is observed, but its musical usefulness must be tested. A counterfactual cue removal on fixed treatment weights is an activity check, not an alternative trained control or proposed runtime switch.

## Retention, raw feedback and verification

All eight midpoint/final model/AdamW/RNG checkpoints are preserved. True-source diagnostics separately retain757real ABA exits,119genuine ABA extensions and4389nonABA positions. The unchanged119position Grieg development query procedure masks5unsupported silence and3unsupported onset labels; no vocabulary is constructed from development.

Every model gets10fixed Op50and12other-source prefixes, up to160raw generated attacks, with failures retained:88reused probes, not88independent works. Matched both-complete cohorts expose early-stop effects. Structural cycle counts are not listening scores. No intermediate or good seed is selected for promotion.

`verify-observed-progress-v191.py` bitexactly replays the final128updates for every run (512verificationupdates, not additional fitted candidates), reproduces40Op50raw probes and verifies the control input column/moments stay exactly0while treatment column is active. `verify-development-v191.py` independently recomputes476source labels/masks and20head scores and checks unchanged checkpoint hashes;12independent source-prefix neural queries check visibility. Model memory/cache remain small in this representation, but minimum-MacBook latency is **not** certified. No Studio/backend/installer/background job changes.

## Fixed-final results

| Measure, mean of seeds or explicit probe count | Zero-cue control | Observed-count cue |
| --- | ---: | ---: |
| NonABA source pitch accuracy,4389positions/seed | 36.48% | 36.53% |
| Exact source exit pitch,757positions/seed | 32.50% | 32.10% |
| Genuine ABA extensions retained,119positions/seed | 69.33% | 68.07% |
| Grieg development pitch accuracy | 16.81% | 15.55% |
| Grieg pitch cross entropy | 3.1378 | 3.1298 |
| Op50 raw cycle8by160 | 16/20 | 14/20 |
| Op50 raw complete160 | 15/20 | 16/20 |
| Other-source cycle8 | 6/24 | 5/24 |
| Other-source complete160 | 21/24 | 22/24 |

The raw Op50 total changes with exposure and seed: seed17gets worse7→9cycle cases;seed29improves9→5. In the14paired cases completing160in both arms, cycle8is**11in each**:2lose the cycle and2newly gain it,9retain it,1has neither. The20paired complete other-source cases have6→5cycles,with3losing and2newly gaining the cycle. These reused structural counts are not listener judgments. All88probes have no24identical-pitch run, but pervasive two-pitch failures remain. Timing is mixed: Op50overlaps53→54/conflicts121→99;other-source overlaps132→142/conflicts369→367.

The treatment input column norms are0.9333/0.8881,whereas control weights and moments stay0. Fixed-weight source ablation removes the cue and changes716/609of5265pitch choices. This shows functional use, not that the cue helps music: the ablation is off the trained input distribution and is not the matched control experiment. Both ablation traces and unchanged checkpoint hashes are retained. Direct source-target recomputation checks all21,060final source predictions,including nonpool counts, independently of deriving those counts by subtraction.

`verify-progress-cache-v191.py` also replays all88raw probes and checks selected native recomputations on their **own generated histories**, requiring count equal to actual supplied history length, past cue column always0, identical next-class choices and close probabilities. No source-successor labels are assigned to these histories. Tensor-cache size is84elements (48hidden+36currentfeatures),plusexisting scalar/dictionary state; this is not process memory or a hardware benchmark. Future GUI/backend integration must supply a consistent context start: truncating the incoming history changes the meaning of this cue and is not silently treated as a global project index.

Decision: **NO PROMOTION**. The explicit observed-count cue learns an effect but does not demonstrate stable loop reduction or musicity. This rejects this tested cue/training configuration, not every possible representation of musical form. Do not extend its budget or present it as a phrase-planning fix. Existing old weights, prior replay failures, source/development split and installer remain unchanged.
