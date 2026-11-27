# v353–v354: add authentic contexts while keeping the original objective

2026-11-27. Research only; no Studio/backend selection or installer change.

## Question and controlled change

v351 redistributed a fixed budget and reduced short-context exposure. This experiment keeps every original main view and its loss coefficient intact, then tests whether added authentic sparse lengths help versus matched extra length8 views. It does not assume that the earlier reduction was the sole cause of C4 locking.

Same two v338 TRAIN-fit initial models, timing vocabulary and first600 expanded v340 main batches of72. Both new arms retain the exact original source contexts, successors, order and full coefficient1 complete-note main loss. In each batch they additionally share18 TRAIN source positions (six old-vocal, six Torinesi, six expanded-solo), restricted to16available past notes. Control uses the last8; intervention uses genuine last5,6,7,9..15 histories, with extra repetitions of5/6 to match input budget. No generated past, synthetic successor, teacher loss or inference modification.

The18-slot sparse template contains each of5,6,7,9..15 once, six more5 and two more6, shuffled independently of labels. Its sum144 equals18×8. Actual past length16 ensures no clipping. Per arm/seed:43,200 main target instances plus10,800 extra, with main335,883/336,390 note tokens and extra86,400 (seeds17/29); both parts match exactly between paired arms. Views/draws are not independent works or new repertoire, and the original19,783-position expanded source pool is not a newly collected dataset.

Objective is main complete-note CE plus0.25×extra complete-note CE, not a combined90-example mean that would dilute main weight. Main includes pitch+.25(duration+wait+interval), as does extra. Since the last observed pitch remains unchanged by cropping, the original interval target stays valid. First wait/interval are encoded normally after cropping. Shared parameters and gradient clipping can still cause interference; preserving input counts and coefficients does not guarantee unchanged predictions.

Two seeds×two arms×600steps=2,400 new candidate updates. Fresh AdamW1e-4, per-step seed+354000+step, end-of-step RNG hashes recorded. Equal note tokens/targets/updates are not a guarantee of identical masks on semantic positions or kernel time. Initial full bytes match earlier verified baselines. The models have unchanged parameter counts and full128-pitch support, including legitimate repetitions.

## Evaluation

Frozen protocol retains v351 source/native/curve gates, source TRAINexit>=70% and continuation>=90%, F5 generatedSame8=0 in both policies, plus explicit zero model-created24-note same runs in ALL ordinary sampled/greedy tests. No F5-only approval. Requested5,6,7,9..15 curves must gain>=2pp with no NLL regression versus initial AND matched control in old/new domains and both seeds. These curves are correlated new views of reused1,240old/527Rieding positions, not fresh work-level tests or significance evidence. Rieding is one work; human musicality/rhythm and cross-style generalization remain unapproved.

Preparation checks source provenance and true labels; the independent verifier re-encodes every added context in both arms directly from source notes. It also replays all optimizer updates, verifies the full-weight objective arithmetic and unchanged main token traces, independently reconstructs all-length DEV curves, and checks native traces including the two-C4 failure. No post-prediction cap, replacement, reroll or prefix rewrite.

Existing source contracts/credits and personal research restrictions remain; no commercial, minimum-Mac latency, listening or Studio approval. Full initial/final/optimizer archives are preserved; intermediate snapshots remain external, not a complete workspace backup.

## Results: not qualified

| Arm | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Exact exit /62 | Old TRAIN exit /173 |
|---|---:|---:|---:|---:|---:|
| eight 17 | 305 | 130 | 21 | 9 | 141 |
| sparse 17 | 312 | 132 | 22 | 8 | 140 |
| eight 29 | 306 | 117 | 25 | 5 | 148 |
| sparse 29 | 293 | 123 | 21 | 6 | 147 |

Both sparse arms retain old/new TRAIN exit and continuation gates; legitimate TRAIN continuation is113/113 and95/95. Real learning is measurable: sparse-view Rieding accuracy improves+2.31pp and+2.09pp versus matched controls, satisfying that domain gain criterion in both seeds. Old-vocal gains are+0.44pp and−0.38pp, failing the joint requirement. NLL improves in both domains/seeds, not a music-quality certificate. Rieding is one reused work and its10views per position are correlated.

Both sparse greedy models still produce24 new C4 after the two-C4 prefix in `short2-input9-stream17`. The supplied prefix has two notes; the complete visible run has26, not24 supplied. Matched controls have ordinary max generated runs6/10, versus24/24 in sparse. The v355 descriptive scan exhaustively inspects all660 archived ordinary traces and preserves the input, full24-note output and same-case control output with archive hashes (`reports/retained-base-runs-v355-audit.json`). No new training or retrospective change to preregistered gates.

This recurrence while keeping all original main views and coefficient1 rules out the claim that reduced short-context counts alone are a sufficient explanation in this tested design. It does not prove all added-length policies fail: extra gradients and clipping still interact through shared parameters. Continuing the same coverage-only intervention is not supported as a repetition cure.

Ordinary Same8/alternating8 totals: eight17 sample3/0,greedy0/10; sparse17 sample4/0,greedy2/10; eight29 sample6/0,greedy1/2; sparse29 sample5/0,greedy1/22. Same8 case counts alone hide worsening run lengths (seed29 has one greedy Same8 case in both arms, but length10→24), while two-note cycles can worsen substantially.

F5 generatedSame8 sample/greedy: eight17 0/0,sparse17 0/0; eight29 3/1,sparse29 2/0. These partial improvements do not justify selection while ordinary C4 and alternating loops remain. No candidate qualifies or is installed.
## Completed independent verification

All2,400 candidate updates were independently replayed across processes with exact combined/main/extra losses, main/extra token traces, RNG hashes, final weights, optimizer and RNG. Combined objective arithmetic was separately checked against main+.25extra, and original main token traces match the unchanged source batches. Paired RNG end states match in both seeds, not a claim of identical masks on semantic positions.

Four full initial/final/optimizer archives are verified. All43,200 added contexts (both policies across both seeds) were independently re-encoded from source notes, including first wait/interval and true interval targets; all draws are TRAIN-only and rebuilt exactly. Raw-note differently batched curves check169,632 baseline/final queries, maximum NLL delta3.547e-7. All source/gates and2,640 scalar repeat decisions are recomputed. All26,352 native/F5 note pairs are structurally and visibly checked;1,440 selected pairs are independently regenerated exactly, with no claim of regenerating the remaining pairs. Receipt: `reports/added-lengths-v354-verification.json`.

The explicit ordinary24-new-note gate rejects both sparse candidates despite their instrument-view gains. Further coverage-only budget changes are not supported as a sufficient remedy. Future work must examine sequence behavior/context representation against the already archived prior experiments, rather than assuming another sampling adjustment will solve the loop. No new method is certified by this failure.
