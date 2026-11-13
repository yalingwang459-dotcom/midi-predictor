# v155 — jointly adapt the preserved core and source-context residual

2026-11-13 (Asia/Shanghai). User authorization is to keep executing the next research/training/check steps within the turn, not stop after a completed comparison and ask for another “下一步”. This does not create a persistent unattended scheduler or authorize a premature Studio update.

## Diagnosis before the new trial

Read-only decomposition replays all30native cold96outputs of the two v154 source-expansion finals exactly. It records the actual core, residual and combined conditional logits under the same observed histories. The combined model is unchanged; neither component is deployed as a different decoder. The first entry into a24same-pitch output window may be a change from the preceding pitch; therefore `cold-components-v155-first-repeat.json` samples the following step, the first repeated transition. Keep the entry readout and first-repeat readout separate.

Seed17has0cold same24cases but severe directional drift. Seed29has12cold same24cases; window starts are6,15,15,23,23,24,24,31,40,23,23,63(zero-based output indices). At the first repeated transition the core favors zero interval in12/12, the residual in10/12 and the combined model in12/12. Neither the old frozen core alone nor the residual alone is proved to be the cause. No true source next note is assigned to these synthetic/self-generated histories. This motivates a controlled trainability intervention, not a rule or a causal conclusion.

## Matched trainability intervention

Control: both completed v154source-expansion runs,256updates/seeds17and29. Treatment: two NEW256update runs from exactly the same expanded initial tensors, training all core and memory parameters jointly instead of memory parameters only. Initial state hashes and all0/128/256source/suffix schedule digests must match each cached control. Same architecture, timing vocabulary, source labels, batch128, genuine half-short suffixes, AdamW.001/decay.01/clip1 and four-head CE weights1,.3,.3,.3. Only parameter trainability changes. Old core parameters must actually change; no output correction, repetition cap, resampling, ranking, forced cadence/rest/turn or source retrieval.

Actual sampling in BOTH compared runs is32old+32horn+16complete+16BWV1002+16legitimate-repeat+16Purcell. The frozen protocol inherits a v154sampling sentence describing its earlier complete-versus-BWV1002 comparison; this sentence does not describe a new sampling change here. The protocol's explicit `change` and cached-control selection name the correct sole intervention, and every source/suffix schedule hash is checked. Preserve the protocol unchanged rather than retroactively altering its hash. Whole BWV1002 remains a single within-source-Voice TRAIN family. Previously frozen heldout families are unqueried for training, and no new external data enters.

Full-core learning is not a generally new idea: v131joint core/residual runs already existed under different source/context schedules and had mixed/negative outcomes. This narrowly tests the current verified source expansion and short-context setup; it does not recycle an old idea as a guaranteed cure. No best-seed selection. All0/128/256weights, optimizer states and RNG are preserved.

## Evaluation and verification

Both seeds: all30reused real-prefix96/32cases and15fixed single-note cold96cases, old1673validation rows and7077new TRAIN-source fits. Report same24,cycles,directional24,physical endpoint contact, pauses, duration variety and coverage together. The paired report checks allinitial and source/suffix schedule hashes against the cached control. Independent checkpoint verifier replays each final128update half (256replayed updates total) and compares model and optimizer tensors bit-exactly; selected8raw96trajectories must also replay exactly. Replayed updates are verification, not additional experimental optimization.

Results and decision are recorded in `reports/full-core-v155-{training,paired,verification}.json`. Source top1/fit and successful software checks never certify musicality or minimum-Mac full-request latency. Existing Studio/backend/installer remains unchanged. No job is scheduled after the active turn.

### Completed paired outcomes

|Raw96diagnostic|Cached frozen core|Joint core+residual|
|---|---:|---:|
|Real-prefix same24 /60|7|12|
|Real-prefix cycles /60|14|25|
|Real-prefix directional24 /60|43|44|
|Real-prefix physical endpoint contacts /60|35|41|
|Cold same24 /30|12|15|
|Cold cycles /30|12|19|
|Cold directional24 /30|15|15|
|Cold physical endpoint contacts /30|8|8|
|Real-prefix cases with varied durations /60|37|25|
|Cold cases with varied durations /30|12|17|
|Any positive-wait case, real /60 and cold /30|0 / 0|0 / 0|

All90new trajectories complete96attacks; there is no early stopping improvement. Seed17still has0cold same24 but15/15directional24 and now4cold cycles; seed29now has15/15cold same24. Neither seed is selected as a solution.

Old-validation source pitch accuracy improves25.37%→26.03%averaged over seeds; admitted BWV1002TRAIN pitch fit improves29.87%→31.09%. Both single-source summed head NLLs improve, while autoregressive repetitions/drift worsen. Thus improved one-step likelihood/accuracy is insufficient evidence of usable sequential prediction. This is a measured mismatch, not proof of a unique cause, not an aesthetic score, and not permission to train on fabricated source answers after generated histories diverge.

Decision: reject promotion and retain allfailed results. Joint adaptation is not the demonstrated fix for the present setup. More identical epochs or a selected seed would not be a justified next experiment. Further research must address sequential behavior under a source-supported objective, reviewing previously failed trajectory/phrase/future-head experiments before proposing another auxiliary loss; keep the proper source/target distinction and all regression gates. No deployment, installer or persistent background job.
