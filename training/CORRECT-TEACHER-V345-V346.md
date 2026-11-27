# v345–v346: filter teacher correctness, with a matched selection control

2026-11-27. Research only. No Studio/backend selection or installer update. Results and verification receipts below determine whether this experiment qualifies; high repeat recall alone is insufficient.

## Why this experiment

v343 preserved the initial teacher's high continuation recall together with its wrong same-pitch preference. v345 examines the original 13,803 old-vocal TRAIN anchors per seed, then freezes training-loss masks before any v346 update. Teacher top-1 is correct on 4,370 anchors (seed17) and 4,504 (seed29). Of 13,464 background anchors, 3,754/2,868 wrongly predict the last pitch when the source next note changes. The 339 continuation anchors have 339/338 correct predictions. Source repeat exits were excluded in v342/v343 and remain excluded here; their supervised learning remains in the common batches. Filtering alone therefore does not supply missing correct teacher exit knowledge. In particular, this is not a new claim of architecture incapacity: v338 previously passed the old/new TRAIN exit and continuation gates from a different starting state. The current shared initialization intentionally isolates filtering and begins with known incorrect exit behavior.

The word “correct” here means exact TRAIN next pitch, not a musically certified teacher distribution. The teacher's residual soft probabilities may still be wrong, and pitch correctness does not certify rhythm.

## Frozen matched design

Both new arms use identical complete initial states from v343, the same 1,152 expanded v340 batches per seed, batch72, fresh AdamW1e-4, dropout RNGseed+342000, complete-note supervised loss and coefficient-one pitch KL. All 19,783 existing solo positions are visited once/twice per arm; no new corpus or fabricated F5 targets.

Correct arm selects eligible anchor occurrences for which cached teacher top-1 equals the TRAIN target. Matched arm uses separate Python RNGseed+345000 to select the same number of occurrences within each (source continuation/background cohort, requested length) stratum of every batch. Duplicate draws count as separate occurrences. It may also select correct examples, so it is a random selection control, not an exclusively incorrect teacher.

KL is the sum of selected query KLs divided by the original number of eligible queries in that batch, not the surviving count. This preserves equal selected coefficient exposure across the paired arms without amplifying survivors. Different probabilities and gradients are expected. Relative to v343 full preservation, both masks reduce overall teacher exposure; v343 full/no-KL arms are reused references, not newly counted training. The direct policy comparison is correct versus matched. Source work, exact target pitch and same/change subtypes within the background stratum are not count-matched; any effect belongs to the whole selection policy, not proof that correctness alone is the mechanism.

Across 1,152 batches, seed17 has20,252 original eligible occurrences and11,049 selected in each arm (matched9,041 teacher-correct); seed29 has20,269/11,292 (matched9,310 correct). No batch has zero selected anchors. These exposure fractions differ from unique-anchor accuracy because common batches oversample authentic continuation examples.

Four new runs ×1,152 =4,608 candidate updates. Labels determine TRAIN loss masks only; pitch inference receives past observed notes, never successor labels or teacher outputs. The complete 128-pitch support including same-pitch is retained. No cap, reroll, pitch substitution, user-prefix rewrite or inference repair.

## Acceptance and limitations

Keep v343 source/NLL/cohort/native/F5 retention gates, old TRAIN exits>=70% and continuation>=90%, and solo TRAIN gain>=2pp over initial baseline. Additional joint old DEV diagnostic requires repeat recall>=90% AND binary change recall>=70%. A wrong but different pitch is not exact-note or musical success. Fixed tests are repeatedly inspected research DEV/F5, not blind generalization or human approval.

No commercial licensing clearance, independent-style listening approval or minimum-Mac latency certification. Existing source credits/contracts remain. Initial/final/optimizer archives are backed; intermediate snapshots are external, not a full workspace backup. No inference changes or automatic model promotion.

## Results: rejected

| Arm | Old DEV /1240 | Repeat TP /63 | Wrong same FP /62 | Exact exit /62 | Old TRAIN exit /173 | Rieding /527 |
|---|---:|---:|---:|---:|---:|---:|
| matched 17 | 353 | 39 | 40 | 6 | 48 | 100 |
| correct 17 | 341 | 36 | 37 | 6 | 49 | 103 |
| matched 29 | 372 | 56 | 56 | 1 | 52 | 118 |
| correct 29 | 360 | 56 | 56 | 1 | 52 | 117 |

Correct selection reduces old DEV total pitch accuracy by12/1240 versus the matched control in both seeds. Seed17 has three fewer false repeat decisions but three fewer genuine repeats; seed29 has identical repeat confusion. No stable source benefit. Every run fails the old TRAIN exit gate and both additional joint DEV gates. Exact exit pitch remains6/62 and1/62 for the correct arms.

Generated Same8/alternating8 totals across ordinary primary+short suites: matched17 sample2/0,greedy0/0; correct17 sample1/0,greedy0/0; matched29 andcorrect29 both sample0/0,greedy3/0. Zero ordinary greedy Same8 for seed17 is therefore also achieved by its matched control, and F5 still fails. Every arm has a F5 greedy case with48 visible identical notes:24 supplied plus24 newly generated. Prefix-visible counters are reported separately; supplying a long run is not itself counted as a model-created run.

A descriptive per-prefix read of the archived F5 greedy traces confirms this is not only a 24-note-prefix stress failure. For seed17, just two supplied F5 notes cause 24 newly generated F5 notes in both matched and correct arms. For seed29, four supplied F5 notes cause eight more F5 notes, while twelve supplied cause24more; filtering does not change these counts. A single supplied F5 immediately changes pitch in all four arms, which does not erase the two/four-note failure. These are deterministic research rollout observations, not claims about every input or the unchanged Studio backend.

The filtering proposal is rejected as a sufficient solution. This is not proof all teacher filtering is impossible, and no coefficient search was performed. The measured correct-versus-matched result does not justify more training of this same design as an improvement. Before another retention trial, the candidate must fit authentic TRAIN exits and continuations together; v338 demonstrates this can be achieved in this representation. Subsequent work must preserve that balance rather than start from near-always-repeat exit decisions.

## Completed verification

All4,608 new candidate updates were independently replayed in another process, with exact per-step loss/KL/eligible and selected counts, final weights, optimizer and RNG. Four complete initial/final/optimizer archives and all source scores/gates were checked. Every archived native/F5 note pair was structurally and prefix-visibly checked (17,568 pairs);960 selected pairs were regenerated exactly, with no claim the other pairs were regenerated. All2,640 source repeat decisions were independently recomputed using scalar confusion accounting and a different batch size. v345 recomputed27,606 teacher queries, rebuilt every mask exactly and separately checked all2,304 per-seed batch mask pairs for TRAIN-only correctness and cohort/length occurrence-count matching. Machine receipts: `reports/correct-teacher-v345-verification.json` and `reports/correct-teacher-v346-verification.json`. Verification replay updates are not additional candidate training.
