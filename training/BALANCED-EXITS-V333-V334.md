# Repeat exit/continuation training v333–v334: rejected candidates

2026-11-26. Six candidates actually trained, with 6,000 candidate updates and 6,000 separately accounted exact replay updates. No new repertoire, Studio changes, installer, musicality acceptance or minimum-Mac latency certification.

## v333 matched rehearsal

Both seeds17/29 start from corresponding v329 relative final models, with fresh AdamW3e-4 and 1,000 updates per arm. Both optimize the same full pitch/rhythm/interval objective. The common48 TRAIN examples are balanced by domain/context length. Uniform adds24 ordinary L16 TRAIN examples (12/domain). Balanced substitutes six authentic repeat exits and six legitimate repeat continuations per domain. No target is fabricated/relabelled. All128 pitches including same pitch remain available; no runtime repetition limit, retry or correction is applied. This repeats a previous rehearsal hypothesis on the new model family, not a claim that rehearsal has never been tried.

Protocols and batch draws are frozen before training. Data remain the existing mixed-role TRAIN corpus; repeatedly inspected development and rollout suites are not fresh final holdouts. Parent native scores are reused, not counted as new generations. Temporal targets are autoregressively teacher-forced in training as before; generated timing feeds back during native continuations.

Diagnostic TRAIN gates were fixed at at least70% exact exit accuracy in each domain, at least90% genuine continuation accuracy, and no background accuracy regression against the corresponding v329 parent. Source DEV correctness/NLL/cohorts and per-suite sampled/greedy Same8/AB8 must also not regress; balanced-vs-uniform results are reported. Exact next-pitch matching is a retention diagnostic, not a sufficient or necessary definition of musicality. No gate automatically promotes a model.

| Seed / arm | Old TRAIN exits /173 | New TRAIN exits /55 | Old genuine /113 | New genuine /95 |
|---|---|---|---|---|
|17 parent|0|1|113|82|
|17 uniform|3|3|110|90|
|17 balanced|76|43|112|95|
|29 parent|0|3|113|74|
|29 uniform|6|3|112|90|
|29 balanced|76|50|112|93|

This is real improvement in learning TRAIN exits without destroying TRAIN continuation accuracy. Old exit accuracy remains44%, below the declared70% threshold. On old DEV exits the balanced models get7/62 and3/62, while legitimate continuations get32/63 and48/63 (parents0/62 exit,63/63 and62/63 continuation). Thus generalization and retention do not follow from TRAIN gains.

Native counts are trajectories containing an eight-note same-pitch run (Same8) or eight-note two-pitch alternation (AB8), summed over primary/short suites. Each sampled run has110 cases; greedy has55 unique inputs,24 generated notes per case:

| Seed / arm | Sample Same8/AB8 | Greedy Same8/AB8 |
|---|---|---|
|17 parent|1/0|10/2|
|17 uniform|2/0|5/14|
|17 balanced|6/0|1/1|
|29 parent|0/0|7/9|
|29 uniform|1/0|8/6|
|29 balanced|3/0|1/0|

All four candidates fail. Balanced17 still has24 consecutive identical generated pitches in `Rieding-movement2-stream17`; balanced29 has22 in `legacy-case31-stream17`. Sampler regression is not hidden behind improved greedy counts. Exploratory wider-pattern checks also find primitive four-pitch motifs repeated3times in16/55 and4/55 balanced greedy trajectories; strict one-direction runs of8intervals occur in30/55 and48/55. These are descriptive flags that can include legitimate motifs/scales, not standalone aesthetic verdicts.

## v334 learned generative repeat/change factorization

Because v333 still has a24-note collapse, a second experiment adds a129-parameter learned repeat/change head to the relative model (total298,013 parameters). Let r be its repeat probability and q the conditional distribution over the127 pitches different from the previous pitch. The normalized128-pitch marginal is P(last)=r and P(other)=(1-r)q(other). The previous pitch is absent only from the *change branch by definition*; it always remains in the full marginal. There is no maximum repeat count, pitch replacement, retry or fixed musical interval restriction.

The model starts from the same v329 parents as v333, with all inherited weights identical and new action weights/bias zero (initial50/50 action probability). Both seeds use exactly the1,000 balanced v333 batches, same optimizer/LR/dropout stream and full objective, now using the normalized factorized pitch likelihood. Repeat labels derive only from actual gold pitch equality, never from input metadata. Proper pitch NLL equals BCE(repeat/change) plus conditional pitch CE on actual changes. No additional repetition penalty is used. Two models add2,000 new candidate updates; the two reused v333 balanced controls are not newly trained again.

Three policies are kept separate: full128-marginal sampling, joint pitch argmax, and hierarchical argmax (choose the higher-probability learned action first, then the highest conditional pitch). Hierarchical argmax is **not joint MAP**, and changing this policy changes output behavior; it must not be presented as a weights-only improvement. Both greedy policies use greedy timing; sampling uses the full marginal. All three produce raw outputs with no edits. The action topology is a model experiment, not evidence that adding a head solves musicality.

| Seed / decision policy | Old TRAIN exits /173 | New TRAIN exits /55 | Old TRAIN genuine /113 | New TRAIN genuine /95 | Old DEV exits /62 | Old DEV genuine /63 |
|---|---|---|---|---|---|---|
|17 joint|65|45|112|94|3|54|
|17 hierarchical|96|50|105|87|10|18|
|29 joint|90|46|109|93|6|41|
|29 hierarchical|109|49|91|85|12|3|

Hierarchical policies improve some exit decisions but severely lose legitimate repeated targets on DEV, and seed29 also fails the90% TRAIN continuation threshold. Neither reaches70% old TRAIN exit accuracy. All policies fail their diagnostic gates.

| Seed | Sample Same8/AB8,110 cases | Joint greedy Same8/AB8,55 | Hierarchical greedy Same8/AB8,55 |
|---|---|---|---|
|17|8/0|6/1|0/1|
|29|3/0|2/0|0/0|

The apparently clean hierarchical Same8 results are misleading alone: in these tests both hierarchical policies generate **no adjacent same-pitch pair at all** (maximum same-pitch run1), yet repeat four-pitch motifs in14/55 and20/55 trajectories and have long strict-direction runs in35/55 and39/55. Joint greedy still has full24-note same-pitch trajectories (five and one cases). Sampling still has long same-pitch runs (maximum12 in both seeds). The observed absence of24-note hierarchical runs does not establish a general guarantee, preserved musical repetition or improved musicality. No v334 candidate is promoted.

## Verification and recovery

v333: all4,000 updates replayed exactly, matching losses/final weights/optimizer/RNG. All draws are independently checked TRAIN-only with the intended shared48 and extra-strata counts. Full TRAIN/DEV metrics, gates and archives are recomputed/checked. All15,840 new native pairs structurally checked;576 selected pairs regenerated exactly.

v334: all2,000 updates replayed exactly, with full final state equality. Inherited initialization and zero new action parameters verified. All128×128 last/next pitch combinations have finite normalized marginal support including same pitch; probability mass and NLL decomposition independently checked. All source/fit/gates recomputed; all10,560 new native pairs structurally checked;432 selected pairs regenerated exactly. Other pairs in both experiments were not independently regenerated. Wider-pattern analysis is explicitly post-trial exploratory, not a preregistered musicality gate.

Totals:6,000 actual candidate updates,6,000 replay updates,26,400 new native pairs checked,1,008 selected pairs regenerated. Six complete final model/optimizer/RNG archives and deterministic native gzip files are committed under `balanced-exits-v333/` and `action-notes-v334/`; per-candidate reports contain hashes and archive names. v323 dataset/vocabulary and previous parent backups are already committed. Intermediate snapshots remain external; this is not a whole-workspace backup. Existing source-role, repeatedly reused development and licensing limitations remain.

The next priority is distinguishing full-TRAIN input ambiguity/optimization/capacity limits and preserving genuine repetitions across independent source groups. Neither simply extending the same rehearsal nor choosing the policy with the fewest repeats has established a usable model. The failure of these trials does not prove a universal cause or that all repeat/change modeling is ineffective.
