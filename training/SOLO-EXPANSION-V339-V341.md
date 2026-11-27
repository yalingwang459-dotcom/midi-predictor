# Solo repertoire expansion and visible repetitions v339–v341

Completed 2026-11-27 (Asia/Shanghai); protocols were frozen on 2026-11-26. Research only: all four candidates fail retention/continuation gates. No Studio/backend selection/installer changes or listening/Mac-latency acceptance.

## Source admission and fidelity

Five complete work/collection groups are explicitly admitted/reused for personal TRAIN research. This is activation of previously verified material, not newly acquired/blind compositions. No movements from these groups may later be called fresh holdouts.

| Group | Actual successors |
|---|---:|
|C.P.E. Bach Wq132 selected tie-free solo-flute spans|296|
|Quantz Capricio selected solo-flute spans|617|
|Kopprasch Op6 historically eligible solo-horn spans|11304|
|Sitt Op32 whole accepted monophonic study outputs|3998|
|Cavallini Thirty Caprices five accepted pieces|3568|
|Total|19783|

There are80 continuous source lines/spans across five groups, not80 independent works. These supplement the existing50 vocal groups and one Torinesi collection. Sitt's earlier TRAIN-candidate status is explicitly admitted here; previous transfer evaluation/historical training exposure is disclosed. All50 reserved Arban outputs are excluded. Protected exact group IDs remain excluded; earlier finite lineage screens are not exhaustive alias/pretraining/copyright clearance.

CPE/Quantz and horn records are verified notation-observer spans, with unsupported boundaries/ties/grace cuts retained; Sitt/Cavallini use whole accepted compiled performance outputs. These observation contracts are mixed and not claimed identical to expressive performance. Concert pitches, default/performed velocities, rational durations/gaps, source indices and attribution remain unchanged. No highest-note extraction, chord deletion, cross-span stitching or invented terminal successor. Independent checks reconstruct every19,783target and306,928past-note instances from archived sources. Original BY-SA2.5/3 editions and PD-declared Cavallini headers/credits remain; personal research does not confer production/commercial weight clearance.

A fixed Mutopia revision was fetched via Git after the API returned403. An initial broad grep was stopped and replaced by source-only scanning, then bulk text-blob fetching avoided slow one-by-one requests. The completed metadata query contains73 exact single-instrument header entries; duplicates, accompanied parts and non-solo works are included, so this is not73admitted solo works. Training uses the verified archives above, not instrument metadata alone. The initial preparer incorrectly copied a source-description string as characters; no models were loaded/updated. First script/protocol/vocabulary are preserved; the corrected metadata leaves token lists/dataset bytes unchanged. Sitt's historical verification schema is checked explicitly rather than assuming it has a `complete` field.

## Training-only vocabulary and matched trial

Append one duration and seven wait classes from these TRAIN targets, preserving all original semantic indices. Both arms share19positive duration/18nonnegative wait classes. All original weights/rows are copied; new output weights initialize0/bias-8 and the new duration embedding0. New classes change timing normalization, so source and raw native baselines are measured on the expanded-vocabulary initial model; no claim of identical parent sampling. No DEV class is used to choose the union.

Each seed17/29 starts from its canonical v338 width256 parent. Control and expanded arms each run1152updates, batch72, fresh AdamW1e-4, clipping1, unchanged pitchCE+0.25(durationCE+waitCE+intervalAuxCE). Parameters:978,468. Both preserve common vocal24, Torinesi6 and old authentic exit/continuation replay24. Only18slots differ: more Torinesi in control versus the new solo pool in expanded. No group/future labels enter the network, and no runtime repeat limit, retry, forced turn or hierarchy is added.

New positions follow complete shuffled permutations with tails carried across batch boundaries. Each expanded run makes20,736new-source draws and sees all19,783positions at least once (one or two times). This does not mean all six suffix lengths per position or convergence. Whole-group isolation and identical budgets prevent attributing a longer training run to new data. Total actual candidate updates:4,608. Independent verifier processes replay all4,608steps exactly, matching every loss, final weights, optimizer and RNG. Full initial/final/optimizer state is archived per candidate; immutable producer pending-replay flags are resolved by the separate verification report.

## Results and limits

| Seed / arm | New-solo TRAIN L16 correct /19783 | Rieding DEV L16 /527 | Vocal DEV L16 /1240 | Vocal genuine continuation /63 |
|---|---:|---:|---:|---:|
|17 control|4539|100|314|20|
|17 expanded|6012|129|312|19|
|29 control|4651|109|295|24|
|29 expanded|6261|118|302|23|

Expanded TRAIN accuracy is30.39%/31.65%, compared with controls22.94%/23.51% and initial22.99%/24.05%. Both exceed the fixed2percentage-point gain threshold. These are TRAIN fits, not new source tests. Rieding improves in both seeds versus controls, but old genuine-repeat retention does not; both expanded models fail paired gates. Current Rieding has no continuation cohort after three repeated notes, so this is not cross-style repetition validation. All old TRAIN continuation cohorts remain113/113 and95/95; old TRAIN exits reach145/173 and149/173, new55/55both, without resolving held-out behavior.

Same8/AB8 counts below inspect generated notes only; there are110sampled cases,55unique greedy inputs,24generated notes each:

| Seed / arm | Sample Same8/AB8 | Greedy Same8/AB8 |
|---|---|---|
|17 control|3/0|4/3|
|17 expanded|1/0|1/1|
|29 control|3/0|3/11|
|29 expanded|1/0|2/1|

The expanded models' longest runs touching new output on ordinary cases are11and12notes across policies. Greedy strict one-direction runs still occur in49/55 and35/55 cases (controls30/55both). These descriptive flags can include legitimate music and are not independent aesthetic verdicts, but lower same/ABcounts alone do not prove musicality. No model is promoted.

## Prefix-visible statistics and F5 regression

New metrics count the supplied prefix tail together with new notes. A run is counted only if it touches a generated note:24supplied same notes followed by a different note is not a newly extended24run; adding one same note makes a visible25run. Independent window checks validate all prefix-inclusive counts. This closes a known reporting limitation of generated-only flags; it does not change notes or supply training labels.

Before model queries, freeze unlabelled F5(MIDI77), velocity80, quarter-note prefixes1/2/4/8/12/24, two stochastic streams and greedy decoding. Initial models and all four finals are examined. No artificial 'correct next pitch' is attached. Generated-only Same8 can be zero while the user-visible tail is long. Expanded17greedy reaches31visible same pitches on the supplied24prefix:24are supplied and only7new, not31newly generated notes. Expanded29greedy maximum is9. Sampling reaches25visible notes in both expanded seeds, including the already-supplied24. These are diagnostic stress cases, not proof every long repetition is musically wrong or that the model alone created the supplied portion.

The current last16-note observer gives identical tensors for otherwise identical F5prefixes16and24. It cannot distinguish their prior counts from those tensors. This is an information limitation, not proof of the sole loop cause: changing generated timing can change later inputs. Future longer-context/past-summary experiments must use actual past information and preserve legitimate repetition, without inventing F5successors or imposing an arbitrary repetition limit.

## Verification, recovery and next priority

The main suite checks23,760initial/final native pairs and independently regenerates864selected pairs. The F5audit checks2,592pairs and regenerates576selected pairs. Other pairs are not independently regenerated. Source positions, source-only vocabulary, complete-permutation draws, all source/fit/comparison gates, normalized input handling and prefix-visible flags are verified. Four model archives include initial/final weights and optimizer/RNG/loss state. Source positions/vocabulary, immutable protocols, metadata inventory and failed preparer snapshot are committed. Intermediate tensor/checkpoint caches remain external; this is not a whole-workspace backup.

The next priority is retention of valid repeats across works and the observation horizon exposed by visible-history tests. New-source fit/one instrumental DEV gain is useful evidence but not a usable musical model or a reason to distribute another Studio build.
