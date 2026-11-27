# v350–v351: authentic length coverage with exact note-token matching

2026-11-27. Research only; no Studio/backend selection or installer update. This tests the v349 coverage hypothesis, not a guaranteed repetition fix.

## Controlled change

Same two v338 TRAIN-fit initial models and v340 timing union as v347/v348; full initial bytes match. Two newly trained arms per seed,600updates each=2,400 actual candidate updates. Control retains six requested lengths1,2,3,4,8,16. Broad arm exposes authentic last-L source histories across1..16. No model architecture change, teacher loss, generated-pitch corruption, artificial successor, inference cap, pitch substitution or reroll.

Both arms use exactly the same first600 expanded v340 batches of72 source positions/targets. Only the first48 context lengths change. The last24 authentic exit/continuation rehearsal views are unchanged, keeping that source capability represented. Every crop ends at the same last observed note; next-pitch/duration/wait/interval targets remain identical to the source labels. Cropped first wait resets to0 and first interval to255, matching normal note encoding.

To prevent a larger input budget from confounding the experiment, the broad sampler begins with a48-slot length template whose nominal sum272 matches the control: counts5,5,6,6,5,5,4,4 at lengths1..8 and one at each9..16. It shuffles, clips to each source's available past, then adjusts individual lengths by one using a separate seeded RNG until the batch's actual input-note total exactly equals control. Adjustment uses only available lengths, not target pitches or repeat labels. This is broad coverage, not uniform sampling or equal exposure at every length.

Per seed both arms see43,200 target instances, with335,883 /336,390 actual note tokens (seeds17/29), exactly matched batch by batch. Repeated draws are not independent works. Source positions/targets and the10,800 expanded-solo positions in the first600 permutation draws are shared; no new repertoire or complete19,783-position pass.

Fresh AdamW1e-4, same full complete-note loss and per-step seed+351000+step. End-of-step RNG hashes are recorded. Equal input tokens, targets and updates do not imply identical masks attached to semantic positions or identical wall-clock/kernel behavior.

## Preparation and evaluation

All86,400 seed-paired source-position instances were checked for bit-identical control features, unchanged labels and equal token counts;4,320 sampled broad views were independently re-encoded from actual source notes before training. Length16 views identify the available original past. The sampler never reads future targets; the model forward only receives observed past features.

Frozen gates retain baseline source correct/NLL/cohorts, generated and prefix-visible loops, TRAINexit>=70% and legitimate continuation>=90%, and no F5 generatedSame8 in sample/greedy policies. Additional requirement: requested-length5,6,7,9..15 aggregate accuracy gain>=2pp with nonworse NLL versus initial AND matched control in old/new domains and both seeds. This is a practical research threshold, not a significance claim: ten views share the same1,240 old /527 Rieding source positions, with the latter from one work. New views of reused DEV are not fresh holdouts or proof of cross-style generalization.

Full curves include every requested length1..16, retain actual effective-length distributions and are checked against existing metrics at1/2/16. Native tests still matter; calibration or source-note accuracy alone cannot certify musical phrasing/rhythm. Existing mixed source contracts and personal research restrictions remain; no listening, minimum-Mac latency or commercial approval.

## Results: not qualified

| Arm | Old DEV /1240 | Rieding DEV /527 | Legitimate repeat /63 | Exact exit /62 | Old TRAIN exits /173 |
|---|---:|---:|---:|---:|---:|
| six 17 | 307 | 130 | 21 | 10 | 141 |
| broad 17 | 305 | 129 | 18 | 9 | 142 |
| six 29 | 297 | 118 | 24 | 5 | 148 |
| broad 29 | 290 | 120 | 21 | 5 | 147 |

Both broad models retain old/new TRAIN exit and continuation thresholds. This is not generalization: DEV legitimate repetitions fall21→18 and24→21 versus matched controls. Sparse-length Rieding accuracy gains are+2.88pp and+0.70pp versus controls; old-vocal gains−0.06pp and−0.68pp. NLL improves in both domains/seeds, but the preregistered joint accuracy criterion fails. These correlated views from reused positions are not fresh works.

Ordinary generated Same8/alternating8 totals: six17 sample4/0,greedy1/9; broad17 sample4/0,greedy5/3; six29 sample6/0,greedy1/2; broad29 sample3/0,greedy1/18. Broad can trade one loop form for another. Longest generated same runs are24 in BOTH broad greedy models versus11/10 in their controls.

F5 greedy generatedSame8 is0/0 broad versus0/2 control (seeds17/29), while sampled broad0/1 versuscontrol0/3. Good F5 counts do not remove the generic regression.

The descriptive post-training v352 audit exhaustively scans all660 archived ordinary traces across four models/policies. Both broad models produce24 newly generated C4(MIDI60) after the identical supplied prefix[60,60] in frozen case `short2-input9-stream17`, making26 visible C4 total. This is an actual24-new-note failure, not an already supplied24-note prefix or24notes scattered across a melody. The same-case control sequences and archive hashes are retained in `reports/long-runs-v352-audit.json`. Controls still fail other musical criteria and are not approved. No training or preregistered acceptance rule was changed by this descriptive audit.

This tests reallocation of a fixed token budget, not preservation of all original supervision plus extra lengths. Actual length2 first48 exposure falls from4811/4820 control occurrences to3204/3182 broad occurrences. This is a measurable policy tradeoff, not proof it caused C4 locking. A future coverage experiment should keep the common six-length base intact and compare matched added authentic views, with zero24-new-note regressions checked across all ordinary cases as well as F5. No inference cap or artificial successor is justified.

The tested replacement sampler is rejected for adoption. Sparse coverage is not established as the sole repetition cause, and continuing this same policy solely because its NLL improves is not supported.

## Completed verification

All2,400 candidate updates were independently replayed exactly across processes, including losses, actual input-token counts, end-of-step RNG hashes, final weights, optimizer and RNG. Four full initial/final/optimizer archives are verified. Both paired arms also have equal per-step RNG end states, without a claim of identical semantic-position dropout masks. All86,400 source-target instances, frozen length masks and per-batch token budgets were checked. Independent raw-note encodings and differently batched readouts verify169,632 baseline/final curve queries, with maximum NLL delta3.258e-7. All source scores/gates and2,640 scalar repeat decisions were recomputed. All26,352 baseline/final native/F5 note pairs were structurally and prefix-visibly checked,1,440 selected pairs regenerated exactly; the remaining pairs were not regenerated. Receipt: `reports/authentic-lengths-v351-verification.json`. Intermediates remain external, not a full workspace backup.
