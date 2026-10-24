# Function-preserving student-capacity ablation — 2026-10-24

Personal/noncommercial research only. Same mixed-source permissions and teacher cache
as v11/v14: DCMLNC-SA Mozart, OpenScoreCC0quartets, POP909software MITnotice without
blanket underlying-song clearance, and music21individual-encoding restrictions. Teacher
attribution SkyTNT/midi-model (Apache2.0model-card/code notice), SHA256 prefix 82ac8b22 (full hash in the v14 report);
no teacher or raw music redistribution. No app update or commercial/Mac certification.

## Capacity change without erasing existing learning

Keep each v14selected distilled student as a FROZENbase, including its observed-note
embeddings/beat projection. Add a parallel packed2layerGRU, residual width128or256,
reading the same frozen80-dimensional observed-note representations. Add residual
corrections to the four note-event score heads. All residual head weights ANDbiases
start exactly zero, so both new models initially reproduce the old note predictions
exactly. MIDIinvalid pitches are masked after summation. Base parameters receive no
gradients or optimizer decay, and base dropout remains in eval mode during training.

Width128model:863,680total/413,073trainable parameters, approx3.45MBfloat32elements.
Width256model:1,569,856total/1,119,249trainable, approx6.28MBfloat32elements. Both include
the450,607parameter frozen base (some auxiliary heads are unused). These are parameter
storage numbers, not total Python/Torch process RAM. No weights are claimed to fit a
hardware latency requirement merely because the files are small.

This compares two similarly structured residual capacities, not the prior450kmodel
against a randomly replaced network. It does not prove all other architectural choices
are optimal. Different width necessarily changes initialization/dropout dimensions;
predeclared3seeds and shared sample order reduce but do not eliminate variation.

## Fixed training/evaluation

Same frozen v12dataset and its6,553test targets. Same1,152TRAINONLYteacher target cache,
whose checksum/indices/shape/finiteness are verified. The teacher never runs in the
student inference path. Train4epochs per width/seed with AdamW0.0003,main style-balanced
batch96and teacher48,T2,KLcoefficient0.5,clip1. Only residual branches are optimized.
Each4epoch run has416updates (104per epoch),13,312main samples per repertoire,
and19,968total teacher-target presentations with replacement. Repeated cached labels
are not additional music. Same seeds42/43/44,1CPUthread per shard; all6runs retained.

Validation checks are unchanged: both classical-piano/quartet NLLanchors cannot
regress beyond numerical tolerance, and macro-style validation pitchNLLmust improve.
Include unchanged epoch0; never select a test-best seed. Save last4epoch states
separately. Repeat/gap/duration are not inferred as phrase/motive endings. No fresh
style tags or real future onsets/phrase endpoints enter inputs.

```sh
# Run independently for42/43/44with matching v14weights:
python scripts/train-residual-student.py --data training/data/cross-style-replay-personal-v12 --cache training/data/teacher-distill-personal-v14 --out training/runs/residual-student-personal-v15/seed-42 --init training/runs/teacher-distill-personal-v14/seed-42/42-0.5.pt --seed 42
python scripts/merge-residual-students.py training/runs/residual-student-personal-v15 training/data/cross-style-replay-personal-v12 training/runs/teacher-distill-personal-v14 training/reports/teacher-distill-personal-v14-evaluation.json training/reports/residual-student-personal-v15-evaluation.json
```

Before metrics must exactly reproduce v14selected note metrics. Report all selected
and unselected last states, by repertoire and24step past-only feedback on the fixed
source prompts. Head/capacity improvement does not certify natural musical continuation.
After training, benchmark fixed seed42only: warm CPU1thread,100single64context-note
calls after20warmups. Median/P95exclude HTTP/GUI/audio and startup; this Linux-only
microbenchmark cannot certify a minimumMacor end-to-end500ms. Timing does not select
weights. No deployment performed; these metrics do not establish readiness.

Regressions cover functional preservation, base freeze/eval behavior, residual gradient
flow, MIDIvalidity and unreviewed-size rejection. Existing desktop application and user artifacts stay
unchanged; checkpoint folders are isolated under ignored personal research runs.

## Completed results and decision

All six runs completed. Three-seed mean test pitch accuracy, giving equal weight to
classical, pop and traditional repertoires:

| Model | Selected epochs (42/43/44) | Accuracy | Generated same-pitch rate |
| --- | --- | --- | --- |
| v14 distilled parent | 0/3/3 in v14 | 33.236% | 20.833% |
| Residual width128 | 0/2/0 | 33.214% | 20.833% |
| Residual width256 | 0/0/0 | 33.236% | 20.833% |

Epoch0 means the new branch still outputs zero corrections: width256 keeps exactly
the parent predictions while adding computation. Width128's one accepted epoch does
not improve the three-seed test mean. The unselected final fourth-epoch means were
33.310% (128) and33.188% (256); these are diagnostics, not alternative selected models.
Later training often improved overall validation NLL but failed classical retention.
Thus this experiment provides no validated capacity benefit under these data, loss,
and retention constraints. It does not prove larger students cannot learn.

Fixed-seed Linux CPU model-only P95 was2.352ms for the parent,4.695ms for width128,
and6.480ms for width256 (100warm calls,64observed notes). These measurements exclude
the service/application path and do not establish Mac end-to-end latency.

No model is promoted or exported to the desktop. The6,553-target test has already
been inspected in earlier experiments; it is not a fresh confirmatory benchmark.
The unchanged feedback rate and remaining repetitive rollouts do not establish
musical quality. Full per-seed/style metrics, checkpoint hashes and timing scope are
in `reports/residual-student-personal-v15-evaluation.json`. All161training tests pass.
