# Recovering old vocal behavior after solo expansion (v342)

Completed 2026-11-27, Asia/Shanghai. All four models fail. Studio, backend selection and installers are unchanged. No musicality, fresh-test, commercial-rights or minimum-Mac performance approval.

## Question and prior evidence

v340 improved instrumental source prediction but retained only19/63 and23/63 of the old vocal continuation targets. The older v329 relative models still predict63/63 and62/63 on that reused cohort, while having poor native continuations. They are references for a particular learned capability, not musicality oracles.

This is a revisit of training-only retention regularization (including v309), on the newer complete-note, widened, expanded-corpus lineage. It is not a new invention of distillation. Students start from the already-adapted v340 expanded weights, so the experiment attempts to **recover an already-degraded behavior**. Failure here cannot be generalized into proof that preventing forgetting from a different starting point is impossible.

## Matched training and causal limits

Seeds17/29 each run control and retain arms,576updates each:2,304actual candidate updates. Both use identical initial weights, first576v340expanded batches of72, AdamW1e-4, clipping1 and the same supervised pitch/rhythm/interval objective. No new source is admitted in this phase, and the partial additional pass is not advertised as another full traversal of the19783new positions.

Retain adds KL(q_teacher || p_student), coefficient1 and temperature1. Control computes the same term with coefficient0. KL is averaged over eligible anchors, not the full72-example batch. Eligible anchors are old vocal TRAIN queries at lengths4/8/16, excluding the authentic repeat-exit cohort. TRAIN labels are used to select a loss mask, never a network input. All other supervised examples, including real exits and the new solos, remain in both arms. No coefficient sweep or DEV-based checkpoint selection.

Each teacher cache has13803rows over all128pitches. Teacher probabilities come from completed observed context only; no target pitch/time or DEV/F5/new-solo teacher rows are included. Teacher live-cache probabilities, normalization, future-label perturbation invariance and independent double-precision KL arithmetic are checked. All old input tensors are bit-identical to the original macro dataset. This rules out an unnoticed feature-conversion difference as an explanation for this experiment's teacher/student behavior.

The teacher is used only during training. Each final inference run uses one978468-parameter student, raw128-pitch sampling or argmax, and the same duration/wait decoder. There is no probability interpolation at inference, phrase lookup, repeat cap, forced change, retry, reranking or note replacement.

## Results

| Seed / arm | Old DEV L16 correct /1240 | Old genuine repeats /63 | Old exits /62 | Rieding DEV L16 /527 | Full TRAIN-anchor KL after |
|---|---:|---:|---:|---:|---:|
|17 parent v340|312|19|9|129|not measured here|
|17 control|297|18|11|134|0.43812|
|17 retain|307|20|8|101|0.13527|
|29 parent v340|302|23|7|118|not measured here|
|29 control|298|19|7|122|0.40733|
|29 retain|277|8|6|114|0.13591|

The loss is active and reduces TRAIN distribution divergence. It does not recover held-out valid repeats: neither seed reaches the fixed minimum gain of8correct over both parent and matched control; seed29 gets substantially worse. Instrumental retention also declines. All old TRAIN genuine cohorts still fit113/113 and95/95; this does not transfer to the DEV cohort. The source diagnostic is exact next-pitch retention, not a complete definition of musicality, and repeatedly inspected DEV remains nonblind.

Generated-only Same8/AB8 counts (110sample cases,55unique greedy inputs,24new notes each):

| Seed / arm | Sample Same8/AB8 | Greedy Same8/AB8 |
|---|---|---|
|17 control|0/0|3/3|
|17 retain|0/0|1/11|
|29 control|4/0|1/1|
|29 retain|1/0|1/2|

Lower sampled long-repeat counts cannot override lost source capabilities or increased two-pitch cycles. Prefix-visible ordinary cases, and all original F5prefix1/2/4/8/12/24 probes, are retained. In F5greedy, control/retain both have maximum visible runs25in seed17 and5in seed29; this is not a demonstrated effect of KL. Sampling extends the supplied24-note F5prefix to25in all arms. The supplied part is not attributed to model generation. No synthetic gold successor was assigned.

## Verification and recovery

A separate process reexecutes every2,304optimizer step and matches losses, KL values, anchor counts, final weights, optimizer state and RNG exactly. All source metrics, fit/retention/comparison gates and prefix-visible statistics are recomputed. All17,568main/F5new native pairs are structurally checked;960selected pairs are independently regenerated, others are not. Two teacher caches and four complete initial/final/optimizer/RNG archives are committed. Initial teacher archives, source data and earlier backups are already committed; intermediate snapshots remain external. This is not a whole-workspace backup.

The measured teacher DEV references are interpretation-only queries after candidate training, never cached training anchors. Existing mixed source observation contracts, personal-research licensing limits and incomplete cross-style validation from v339–v341 remain.

Next priority: distinguish recovery after forgetting from retention before adaptation. Any subsequent comparison should freeze its initialization and budgets first, preserve a demonstrated starting capability, retain real exit/continuation supervision, and examine raw visible continuations and unseen source groups. Repeating this failed coefficient/budget or choosing only the better seed is unsupported. The visible last16-history alias remains a separate limitation, not a proven sole cause; prior run-cue and persistent-memory failures must not be described as untried cures.
