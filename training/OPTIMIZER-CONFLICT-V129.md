# v129: rare-source gradients and actual one-step optimizer probes

TRAIN-only diagnosis of the four fixed-final v128models. **No usable new model or remedy is established.** There are108independent one-step optimizer counterfactuals on disposable clones, not108steps of continued training. Original weights, full optimizer states, source files and installed Studio remain unchanged. No validation, v112or Boismortier source is scored in these probes.

## Frozen protocol

Before gradients or probes, freeze all four parents, the four genuine Purcell >=8equal-tail exit positions, the two genuine long-tail continued repeats, and8scheduled next windows(steps513–520) from each parent's original source schedule. Regenerating the first512batches reproduces the archived full/common schedule hashes. A fixed384-position TRAIN reference per seed contains128old/128horn/128complete positions; it is a descriptive retention reference, not a heldout or full-corpus estimate.

For each window, independently clone the same final512model and saved AdamWstate, and apply one update using common112, supplementary16, or full128source positions. All use the actual original weighted four-head CE, lr.001, decay.01andclip1. Never chain windows or carry their changed moments to another probe. Saved optimizer states are deep-copied, and parent model/optimizer digests remain identical after every probe.

Once per model, also test: rare4pitch-only CE with saved AdamW; explicit zero gradients on all parameters to isolate momentum/decay behavior; and rare4pitch-only CE with a fresh AdamW. The latter changes optimizer history/bias correction and is not a suggested training reset. These controls are not repeated8times as fake independent evidence. Total4models×(8×3+3)=108one-step clones.

Compute the rare4mean pitch-NLL gradient against common/supplement/full original-loss gradients. Full-batch gradients match the112/128and16/128weighted component identity within the predeclared float32tolerance. Raw dot/cosine describes the infinitesimal loss-gradient direction, **not** the actual clipped, momentum-preconditioned AdamW update. Actual before/after source NLL and argmax decisions are measured separately. An NLLchange beyond1e-6is counted; the threshold was frozen, not fitted to results.

## The simple overwrite hypothesis is not supported here

Every row below counts8independent full128one-step probes from a fixed parent. Negative NLLdelta means lower average rare-source loss.

| Seed/parent | Raw rare-vs-full dot negative | Actual rare mean NLL decreases | Actual NLL increases | Mean NLLdelta | After exact rare pitches /4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17/existing_source | 1/8 | 8/8 | 0/8 | -0.009685 | 0 |
| 17/plus_purcell | 3/8 | 7/8 | 1/8 | -0.004035 | 0 |
| 29/existing_source | 2/8 | 5/8 | 3/8 | -0.002498 | 1 |
| 29/plus_purcell | 4/8 | 8/8 | 0/8 | -0.018694 | 0 |

For the two added-source models,15/16full updates lower the four positions' **mean** NLL, while all four still choose repeat after every probe. This is not per-example improvement or evidence about all512past updates. Six of their seven negative raw-dot cases actually improve mean rare NLL under AdamW, demonstrating why gradient-dot signs alone do not authorize a conflict-projection optimizer or establish destructive interference.

Momentum/decay with explicit zero gradients also lowers mean rare NLL in these final states. Current optimizer history therefore matters. An occasional harmful step exists; neither “no conflict ever” nor “ordinary replay always overwrites exits” follows. Only four source positions, one piece, final states and the next8windows were checked.

## Direct rare-example updates still do not change the winner in one step

For17plus_purcell, the source rare mean NLL starts2.675019. One saved-Adam rare-pitch step changes it by-0.038422; a fresh-Adam step by-0.192503. For29plus_purcell it starts2.256264, with changes-0.096527and-0.315959. All four targets remain wrong and repeated in each of these one-step probes. A stronger decrease on four training points is not a generalization, musicality or optimizer-reset result. Source-reference and legitimate-repeat costs are retained for every probe; no favorable control is selected.

These findings do not prove lack of capacity, adequate data, a unique loss bug or a replacement optimizer. v124alreadyshowed concentrated fitting can learn real exits while forgetting other source music. v125and v128remain mixed/negative retention/generation results. Do not rerun a tiny overfit demonstration as a production fix.

## Posthoc ranking trace, kept separate from the frozen probe

A separate descriptive pass checks every existing v1280/256/512checkpoint, both arms and both seeds, on the same6source positions. It is explicitly posthoc and never used for checkpoint selection. For the added-source finals, the four genuine exit targets rank2–5, while repeat ranks1. For seed17the target probabilities at512are14.4%,3.6%,5.5%,7.9%, versus repeat59.1%,58.4%,60.4%,56.6%. Seed29has targets6.6%,8.9%,25.3%,8.0%, versus repeat47.9%,61.9%,48.3%,46.9%.

The0/256/512trace also contains reversals: some target probabilities decrease during training, and repeat probabilities can rise. Thus final next-step loss improvements do not establish a monotonic training trajectory. Aggregate source75%accuracy or a lower mean loss can coexist with losing the actual single-note competition. This is an observed ranking gap, not proof that a margin penalty, a group-first decoder or another known calibrated gate will solve it.

## Verification and preservation

478unit tests pass. Independent verification reconstructs all100gradient vectors and replays all108optimizer probes, matching every model and optimizer digest, metrics, source schedules and parent nonmutation. A separate unbatched pass loads the alternative full checkpoint archives and verifies72source rankings/probabilities across12snapshots; maximum scalar difference is1.90735e-06. All protocols, fixed source indices, results, summaries and logs are preserved. Disposable probe states can be reconstructed from immutable parents and protocol; none is installed or promoted.

No Mac latency, commercial-model clearance, raw-continuation improvement or musicality approval follows. Next research should examine actual next-pitch ranking and retention on genuine source contexts, with a predeclared matched learning comparison only after reviewing historical source unlikelihood(v18), calibrated repeat gate(v22), trajectory contrast/margin(v32/v35), history/count/width/future-attack and current replay experiments. Negative raw gradient dots or a fresh optimizer's better tiny-pool loss are not sufficient justifications. No hard-coded repeat cap or fabricated generated-context exit label is introduced.
