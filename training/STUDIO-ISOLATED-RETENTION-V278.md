# v278 — strict rhythm isolation and matched background anchoring, rejected

**1,024 actual optimizer updates**, two seeds × two arms ×256. No installation or musicality acceptance. This retains the actual source-fit/forgetting evidence from v277 rather than claiming a new output rule solves it.

## Prior evidence and exact scope

v261used two GRUs with shared embeddings and both paths trainable; v131/v133branched memory and prior multi-task/PCGrad/replay/distillation families already failed efficacy. Independent branches and regularization are not new universal cures. This test changes the strict preservation contract and data/objective package, not history's status.

Each v276expanded parent is copied into:

- A fully frozen original model (embeddings,GRU,role/duration/wait/onset heads), also supplying parent pitch distribution for background anchoring.
- A completely independent trainable copy of embeddings+GRU+pitch head.

Initial five-head functions reproduce the parent. All rhythm-branch parameters remain unchanged throughout; role/duration/wait/onset predictions remain **bit-identical for the identical observed history**. This structural property does not mean generated rhythms match old trajectories: new pitches change subsequent histories, and the frozen rhythm model can still make errors on those histories. No production/latency claim follows. Both branches have native cache init/advance/query with edited previous-note durations; the legacy single-GRU batching helper is explicitly not used.

## Controlled learning

Every update uses all181actual vocal repeated-suffix contexts with requested16history plus32real background targets from24,751ordinary source positions. Background comprises the existing24,994TRAINtargets minus all243observedfour-equal-pitch contexts (including62legacy contexts outside the focused vocal pool). Exclusion is based on observed past, not target or model response. Focus181contains101exits and80continued repeats; all genuine targets retained. Background requested16/32histories, source IDs and lengths are identical by seed across arms,8,192draws/run. Fullbatch focus meanCE + background meanCE gives equal objective weight to strata despite different query counts.

`source_replay` uses these two true-source CE terms. `anchored_replay` adds fixed1.0KL(parent pitch distribution || student) on background only,temperature1. Both compute the same frozen teacher queries; no teacher target is attached to a divergent generated state or focused source exit. AdamW0.001,clip1,256fixedupdates, no hyperparameter/seed/checkpoint sweep. Four runs produce218,112query exposures to already admitted sources, not new independent examples. Same personal-source rights/finite dedup limitations and reused119dev/12sketches remain.

The main comparison isolates KL **given common isolation and replay**. There is no new parameter/data-matched shared-encoder arm; comparison to v277is a changed training/architecture package and cannot isolate rhythm separation as the sole cause.

## Results

| Seed | Arm | Exact exit pitch /101 | Exits wrongly same /101 | Continued repeat correct /80 | Old-task pitch accuracy |
|---|---|---|---|---|---|
|17|source replay|63|29|75|32.31%|
|17|anchored replay|59|34|76|31.66%|
|29|source replay|48|42|76|32.03%|
|29|anchored replay|46|44|77|32.24%|

Old-task parent pitch accuracy was30.29/30.08%. Thus these endpoints avoid v277's large old-task pitch regression, but are far below v277's99/95exact source exits and fail the predeclared focus targets (>=95exact exits,<=4wrongsame,>=78continued). KL trades reduced drift on some cases for weaker source fit here, not a joint solution.

All48raw sketches complete24acceptances with0Same8and0AB8flags. **This does not solve repetition/music quality.** Direction12counts out of12:

| Seed | Source replay | Anchored replay |
|---|---|---|
|17|12|4|
|29|9|10|

The anchored seed17clears some directional cases, but seed29worsens relative to matched replay. Casewise new directional failures remain relative to parent. Seed17also fails matched strict development pitch CE and ordinary repeated-note retention; seed29fails matched direction and parent direction/strict development pitch CE. Both fail generic acceptance plus focus fidelity. No favorable seed or zero-loop proxy selected for release.

## Verification and preservation

Pretraining tests cover identical five-head initialization, independent embedding/GRU storage, unchanged rhythm after pitch parameters are deliberately modified, cached/full-prefix equivalence, previous duration edits, future independence and keeping frozen branch in eval. Post-training verification restores all4finals and2actual parents; checks1,024optimizer counters, entire frozen branch tensors, every background draw/length and source-ID matching; compares all181actual-history rhythm logits bit-exactly to parents and724native queries to batched output (max probability error8.35e-7 within established2e-5). Complete optimizer/teacher/student/RNG/replay trace recovery archive and all failures preserved.

No Studio/engine routing, output mask, forced turn, sampler or source lookup changed. This stage demonstrates strict identical-input timing preservation plus better old-task retention under this package, not successful musical next-note prediction. The unresolved tradeoff is now measurable: retain broad behavior while learning actual source exits and avoiding directional/free-rollout failures. Prior failures constrain any next hypothesis; do not describe another identical run or inference rule as progress.
