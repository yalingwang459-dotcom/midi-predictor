# Raw cycle probability diagnosis v188

This is a fixed-weight diagnostic of all four v187 step2048 models, not new training, a decoding change, a gate, or an installer. The prospective Grieg development boundary and all reserved sets remain unchanged. It measures the probability behavior behind the v187 cycle failure; it does not identify a uniquely sufficient cause or prove an alternative decoder makes good music.

## Exact cohorts and checks

Each model is queried on all5,265real source next-attack positions. The source ABA subset contains876positions:757whose actual next pitch differs from B (source exits),119whose actual next pitch is B (legitimate extensions). These labels are used **only** on the corresponding unchanged original-source histories. An exit prediction different from B is not necessarily the correct next pitch or good music.

All88stored v187 free continuations are replayed without changing any class choice or candidate. Every generated decision must reproduce all five raw argmax classes; all failures/early stops remain. A decision is marked on-loop only when the **previous eight already-generated pitches** form an alternating two-pitch pattern. These contexts have no source-successor gold labels. Pitch probabilities are marginal over the pitch head, not a joint full-note distribution or a listening preference score.

The records retain top5raw pitches/probabilities, entropy, valid mass outside the current pair, invalid pitch mass, same-pitch probability, and probability of returning to the preceding pitch. Per-probe means are retained separately to avoid silently treating many correlated steps as independent compositions. Cohorts differ and conditioning on an already observed loop selects stable cases: source-versus-generated means are descriptive, not a matched causal exposure test.

## Results

| Model | Wrong B choice on757real exits | B retained on119legitimate extensions | B chosen on generated on-loop decisions | Mean B probability on-loop | Mean valid mass outside pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed17/two works | 78 | 77 | 1284/1299 | 77.99% | 21.86% |
| seed17/four works | 94 | 82 | 1482/1518 | 73.80% | 25.35% |
| seed29/two works | 112 | 83 | 431/484 | 54.52% | 44.57% |
| seed29/four works | 155 | 89 | 1449/1506 | 34.84% | 63.33% |

The larger corpus did not simply force probability close to1on the repeating pitch. For seed29/four works, valid alternatives **together** hold63.33%on average, but the preceding pitch still wins1449/1506on-loop decisions. Alternatives are distributed across different individual pitches. This is compatible with better teacher-query scores and continued deterministic argmax cycling; it is not evidence that those alternatives sound better.

An illustrative archived case (four works/seed29,Op50prefix0,decision23) alternates E5/G5. The next E5 gets38.42%,F5gets16.09%,F#5gets13.97%,C6gets9.85%,A5gets4.34%. All other valid notes outside the pair together hold57.52%, yet none individually outranks E5. This example is descriptive and was found after viewing the results; it is not a preselected listening test, an endorsement of those other notes, or a proposed runtime substitution.

Source behavior also matters: four-work models preserve more legitimate source ABA extensions (82/89versus77/83) but choose B wrongly on more source exits (94/155versus78/112). The source-mixture experiment also changed common-work exposure, so these observations alone do not identify why. Do not claim the learned model already predicts all source exits correctly or that only decoding is at fault.

## Numerical and independent verification

All88raw probes reproduce their stored class outputs.340independent full-history queries match cached next-class choices. Maximum absolute logit difference is0.00010014; maximum probability difference is0.000010312. The initial logit-only checks aborted at near-zero float differences1.22e-6and6.29e-5; both failure logs are retained. The final check compares softmax distributions (`rtol=1e-4,atol=2e-5`) and requires identical raw argmax for every head. It records both actual differences. No model or source value was changed to obtain agreement; no bitexact float claim is made for batched versus stepwise arithmetic.

`verify-cycle-probabilities-v188.py` independently verifies all3,504source ABA identities/labels,13,289generated decision identities and loop membership,probability partitions,top5ordering and descriptive aggregates. Four checkpoint hashes remain unchanged.650existing tests pass. The two initialization-check failures caused **zero training updates**; the final completed diagnostic also performs zero updates.

## Research consequence

Retain actual source continuation and exit cohorts as separate diagnostics alongside raw free generation and development queries. A global pitch score alone hides this tradeoff. Do not label generated histories using the original score's later notes, turn all ABA into negative examples, or infer that sampling/reranking solves musicity. The older genuine-repeat replay trial `REPEAT-REPLAY-V125.md` already showed mixed retention/generalization costs, and `HISTORY-USE-V181.md` does not support a blanket missing-memory explanation; neither should be repackaged as a new proven fix. A next model/objective trial needs an explicit comparison controlling source exposure and preserving legitimate repetitions, with all raw cycles and listening limitations retained. **No promotion or Studio change.**
