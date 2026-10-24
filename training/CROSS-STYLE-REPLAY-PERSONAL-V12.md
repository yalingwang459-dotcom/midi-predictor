# Warm-start cross-style continuation with replay — 2026-10-24

Actual additional6epoch training completed for all3fixed seeds. Personal/noncommercial
research only. No app weights, installer or native integration changed.
Mixed-source permissions and attribution remain as in `CROSS-STYLE-PERSONAL-V11.md`;
NC-SA/MIT-software-notice/individual-encoding restrictions are not commercial clearance.
Raw notes and learned checkpoints stay in ignored local data/runs folders.

## Data and frozen evaluation

Reuse the exact v11pop/traditional partitions and Mozart partitions. Replay128targets
from each of the9original CC0quartet TRAINworks. Add128targets from the original
quartet VALIDATIONwork only to validation. The original quartet TESTwork is not read
or replayed. All10external test quartets remain held out. Sonatas/titles/work groups
are checked across partitions; note rows cannot silently override composition grouping.

| Partition | Classical | Pop | Traditional |
| --- | ---: | ---: | ---: |
|Train|5,760|2,553|1,591|
|Validation|1,257|1,280|758|
|Test|2,432|2,508|1,613|

The6,553test targets are copied BYTEFORBYTEfrom v11, with identical SHA256. All3
warm-start before evaluations exactly reproduce the previous stage's after evaluations.
This demonstrates comparability, not untouched validation: the test repertoire has
been inspected in prior exploratory rounds, and the replay design responds to the
previous observed regression. Do not claim a fresh confirmatory benchmark.

Manifest: `reports/cross-style-replay-personal-v12-manifest.json`. Source MXL hashes,
original train/validation partition hash and parent manifest hash are retained. Source
quartets remain named violin-I candidates, not independently verified lead melodies.
They are previously used training works, not newly discovered independent music.

## Fixed training and selection

Warm-start seed42/43/44from the matching v11best checkpoint. Restart AdamW optimizer;
this is continued weight optimization, not restoration of old optimizer moments.
Keep the same449,317parameter model/64note context. Six additional epochs,
lr0.0001,batch96(32per repertoire),replacement sampling,clip1,1CPUthread per shard.
Each run makes624updates and presents19,968samples per repertoire. No style oracle
or actual future phrase endpoint is supplied; only next-note event loss is trained.
Retained distance-head weights are unused and not certified after encoder adaptation.

Evaluate warm-start weights on the NEWvalidation cohort as anchors. Always save
unchanged epoch0as a candidate. An epoch can replace the incumbent ONLYif:
- both classical piano and quartet VALIDATIONpitchNLLdo not exceed their warm-start
  anchors, allowing1e-6numerical tolerance;
- equally weighted three-repertoire VALIDATIONpitchNLLimproves over the incumbent.

The gate optimizes validation loss, not test accuracy, and cannot guarantee each test
style or composition improves. Last trained6epoch weights are saved separately from
selected weights; no old checkpoint is overwritten. All3seeds, including unchanged
fallbacks, are reported. Do not select the best seed using test scores.

```sh
python -m training.cross_style_replay training/data/cross-style-personal-v11 /tmp/next-note-corpus training/data/single-note-clean-grid-v3/manifest.json training/data/cross-style-replay-personal-v12
# Same command independently for seeds42/43/44:
python scripts/continue-cross-style.py --data training/data/cross-style-replay-personal-v12 --out training/runs/cross-style-replay-personal-v12/seed-42 --init training/runs/cross-style-personal-v11/seed-42/best.pt --seed 42
python scripts/merge-cross-style-runs.py training/runs/cross-style-replay-personal-v12 training/reports/cross-style-replay-personal-v12-evaluation.json
```

## Completed results

Selected additional epochs:seed42=0(no new epoch passed),seed43=6,seed44=2. Every
seed actually trained6epochs; selection and training budget are distinct.
Three-seed mean next-pitch accuracy on the unchanged test:

| Repertoire | Warm start | Selected continuation |
| --- | ---: | ---: |
|Classical|32.20%|32.84%|
|Pop|26.78%|27.31%|
|Traditional|36.58%|37.57%|
|Equal-style mean|31.85%|32.57%|

Composition-macro equal-style mean31.09%to31.93%. Piano domain36.00%to36.49%,
quartet28.78%to29.56%. This partly recovers prior regression, but classical remains
below the pre-v11cross-style-adaptation34.68%reference on this same benchmark.
Replay, lower learning rate, more updates and the retention gate changed together;
this is not an isolated causal proof of the replay mechanism's effectiveness.
No statistical-significance or broad musicality conclusion is made.

24self-fed-note diagnostics still fail: pop:428continues repeated77for all3seeds,
and seed44pop:256alternates67/70. Other seeds retain monotone scale runs. Better
single-step scores have not solved musical continuation. No model is installed in
the app, no new user download is produced, and no listening/Maclatency pass is claimed.
Jazz/R&Bstill have no verified independent test group; dataset scope is unchanged.

Artifacts: matching manifest/evaluation JSONreports. Code regressions cover retention
checks, unchanged epoch0eligibility, whole-composition separation, original-test
exclusion and byte-identical test preservation.146code tests pass; that is not a
music-quality certification. Checkpoints stay in
`training/runs/cross-style-replay-personal-v12/seed-{42,43,44}`.
