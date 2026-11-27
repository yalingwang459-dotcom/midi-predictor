# v347–v348: source-timed pitch feedback from TRAIN-fit parents

2026-11-27. Research experiment; no Studio/backend selection or installer change. Genuine TRAIN fit is a starting condition, not musical qualification.

## Starting point and diagnostic

Both seeds start from canonically reproduced v338 width256 weights, expanded to the same v340 timing vocabulary. The initial state bytes and every baseline source metric match the previously verified v340 initial states. Old TRAIN exit/continuation: seed17 123/173 and113/113; seed29 139/173 and110/113. Torinesi TRAIN exits54/55 and55/55, continuation95/95 both. Unlike v343–v346 near-always-repeat teachers, both satisfy the >=70% exit and >=90% continuation TRAIN criteria. They still fail development/native musical qualification.

A frozen first12-extra-batch TRAIN audit has216 history views per seed (72old vocal,72Torinesi,72expanded solo), not216 independent works. Regenerating the last three past pitches changes528/648 and492/648 past notes. Source-aligned next-pitch correct counts decline83→18 and96→32 of216. This motivates a feedback experiment; edited histories are different musical contexts, so the source next note is an alignment/recovery weak label, not a unique oracle and not proof exposure shift is the sole root cause.

The first preparation failed because requested length4 does not guarantee four actual notes near source starts. Zero candidate updates had occurred. Actual history length>3 is now required; the failed preparation source/protocol/draws/log are retained under `research-archives/feedback-v347/first-preflight-*`. No data or trained result was silently replaced.

## Matched training design

Two seeds × source/feedback ×600 steps =2,400 actual new candidate updates. Same v338 initial weights, first600 v340 expanded72-example main batches and fresh AdamW1e-4. Both optimize the full complete-note supervised main loss, with no teacher KL. Each adds18 TRAIN queries: two per old/new/solo domain and requested length4/8/16, restricted to actual length>3. Draws are frozen. Seed17 sees12,312 unique expanded solo positions in main+extra; seed29 sees12,328, from the existing19,783-position pool. This is partial source exposure, not an entire corpus pass or new repertoire.

Both arms sequentially regenerate the last three past pitches with the current model in eval/no-grad mode. Before each prediction all unseen suffix positions are masked, and the target is never read by the feedback generator. Source timing and velocity are retained, explicitly making this pitch-only, source-timed feedback. The source arm then trains on the original history; feedback arm trains on the generated history. Both perform the same number of generation and training forwards with same-shaped dropout paths, although learned histories diverge as models change. The extra loss is coefficient0.5 next-pitch CE only. No stale original interval auxiliary label is applied to an edited last pitch. The main interval/duration/wait losses remain source teacher-forced in both arms.

This revisits the older `scripts/train-multistep-exposure.py` idea in the current complete-note lineage and different starting state, not a new algorithm or guarantee. Results from different historical architectures are not causal controls. Source and feedback arms here are the matched comparison.

## Gates and interpretation

Retain baseline development correct/NLL/cohorts and generated/prefix-visible loop metrics, maintain old/new TRAIN exit>=70% and continuation>=90%, require no generated Same8 in F5 sampled/greedy rollouts and no worsening visible F5 counts. All128 MIDI pitches, including legitimate same pitches, remain possible. No inference substitution, cap, reroll, hierarchy or prefix rewrite. F5 has no invented gold successor and never enters training.

Passing local gates would not establish music quality: regular/alternating patterns, phrase development, rhythm and human listening still matter. Source-aligned recovery targets after altered pitches are a weak assumption; source-timed feedback does not train full native rhythm feedback. Source groups/DEV/F5 have been repeatedly used, so this is not blind cross-style validation. Existing source contracts/credits and personal-research licensing restrictions remain; no minimum-Mac latency or commercial approval.

## Completed training results: rejected

| Arm | Old DEV /1240 | Genuine repeat /63 | Wrong same on exit /62 | Exact exit /62 | Old TRAIN exit /173 | Rieding /527 |
|---|---:|---:|---:|---:|---:|---:|
| source 17 | 309 | 20 | 27 | 7 | 140 | 129 |
| feedback 17 | 305 | 17 | 15 | 11 | 141 | 123 |
| source 29 | 311 | 28 | 27 | 5 | 145 | 114 |
| feedback 29 | 291 | 22 | 27 | 4 | 145 | 120 |

Every final model retains both old/new TRAIN exit/continuation thresholds. This satisfies the planned starting-and-final TRAIN fit check, but not generalization: feedback loses legitimate repeats in both seeds versus source controls (20→17,28→22). Exact exit pitch improves7→11 in seed17 but declines5→4 in seed29. Old DEV total accuracy declines4/1240 and20/1240. Neither feedback model qualifies.

F5 deterministic tests have no generated Same8 in either feedback seed, versus one affected case in each matched source control. However, both initial models already had zero generated greedy Same8, so this partly prevents training regression rather than demonstrating removal of an initial24-new-note failure. Seed17 initial/source/feedback longest visible runs25/48/9; seed29 10/25/6. Seed17 source repeats F5 for24 new notes after24 supplied, while feedback immediately changes after that prefix. After four suppliedF5, feedback immediately changes in both seeds; initial models added6/4F5 and source controls7/1F5. These are fixed research cases, not a universal guarantee.

F5 sampled Same8 affected cases: initial0/1, source0/2, feedback0/3 (seeds17/29). Thus deterministic improvements do not carry over consistently to sampling. Visible runs25 can mean24 supplied plus1 generated, not25 generated; the archived per-case counters preserve the distinction.

Ordinary generated Same8/alternating8 totals across primary+short: source17 sample2/0,greedy0/14; feedback17 sample2/0,greedy2/14; source29 sample7/0,greedy2/3; feedback29 sample2/0,greedy6/7. Generic loops remain and can worsen. A good F5 greedy result is not a music-quality pass.

This trial supports continuing to investigate feedback handling, but its pitch-only/source-timed alignment assumption and source losses prevent adoption. No failed candidate is selected for Studio.

## Verification and preservation

All2,400 candidate updates were independently replayed in another process with exact base/extra/combined losses, generated-pitch change counts, final weights, optimizer and RNG. Four full initial/final/optimizer archives are checked. All source metrics, repeat confusion and gates were recomputed;2,640 source decisions were additionally checked with independent scalar accounting and different batch sizes. All26,352 initial/final native/F5 note pairs were structurally and visibly checked;1,440 selected pairs were regenerated exactly, with no claim of regenerating the remaining pairs. A separate note-by-note generator reconstructed1,512 feedback pitch steps from original source notes and matched the vectorized helper exactly. Hidden suffix pitches and future labels were perturbed without changing feedback inputs; source-note feature re-encoding was exact. All extra draws are TRAIN-only and reproducibly rebuilt. Machine receipt: `reports/feedback-v348-verification.json`. Intermediates remain external; archived initial/final/optimizer states are not a full workspace backup.

The zero-update follow-up [length coverage audit](LENGTH-COVERAGE-V349.md) identifies sparse direct supervision at intermediate lengths as a hypothesis for a future matched authentic-history experiment, not a retrospective change to v348 gates or proof of a sole cause.
