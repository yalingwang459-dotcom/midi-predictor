# v277 — deliberate small-context learnability check, not a production candidate

**1,024 actual new optimizer updates**: two seeds × two fitting scopes ×256. Fullbatch181contexts, so185,344query exposures to181correlated, previously TRAIN-admitted contexts. This is intentionally a memorization/optimization sanity check. No music-quality acceptance, inference correction, installation or new source admission.

## Prior review and fixed comparison

v22already trained a repeat-logit calibration network; v23tested hierarchical repeat/change selection and lost genuine-repeat recall while introducing short cycles. v232supervised summed direction mass but kept exact-pitch argmax and failed efficacy. v101attention replacement, v131prefix memory, larger-capacity and replay trials also failed. They are not untested cures. This stage does not reintroduce those selection policies or claim a novel general remedy.

Both start their corresponding v276expanded final weights, preserving all initial parameters and logits. Same181actual four-equal-pitch contexts (101actual exits/80continuations), requested16causal histories, uniform fullbatch pitchCE, AdamW0.001/clip1, fixed256updates:

- `pitch_head_only`: train existing255-class pitch head; freeze embeddings,GRU and all other heads.
- `pitch_path`: train existing embeddings+GRU+pitch head; other4head parameter tensors remain frozen.

Same architecture and initial weights, different trainable functional capacity. This is not equal effective capacity or universal proof of linear nonseparability. Head-only might behave differently under other optimization/budgets. Only pitch CE is trained intentionally; no normal multitask retention recipe or generated-history target is invented.

## Source observability and fitting

The181source contexts form151exact semantic-input groups (relative pitch tokens,roles,timing and current visible metadata, current completed duration masked). Some exact inputs have multiple actual source successors. The finite unweighted maximum-majority exact pitch fit is177/181=97.79%; binary repeat/change fit178/181=98.34%. These are diagnostics of this16-note source table, not population bounds or a claim that only one music continuation is correct.

| Seed | Scope | Context pitch accuracy | Exact actual exit pitch /101 | Exits wrongly same /101 | Genuine continued repeat correct /80 |
|---|---|---|---|---|---|
|17|head-only|46.41%|5|92|79|
|17|pitch-path|97.79%|99|1|78|
|29|head-only|46.41%|4|94|80|
|29|pitch-path|95.58%|95|4|78|

Thus this small existing model can fit nearly all these observed next-note labels when allowed to alter the preceding network and repeatedly optimize the tiny pool. Its dimensional capacity is not categorically incapable of this finite mapping. This does not prove sufficient source exposure in ordinary training, a unique loss/encoder root cause, cross-style knowledge or general musical continuation. In v276 each expanded position appeared1or2times; here every context appears256times. Do not call this new data or successful broad training.

## Free continuation and regressions

Pitch-path17 has no Same8/AB8/Direction12 on the fixed roster but completes only11/12cases: `F5turn4` stops after9generated events with `unsupported_grace_timing`. The other heads' weight tensors are frozen but their GRU inputs change; frozen weights do not preserve their function when shared representations move. Pitch-path29completes12but retains8Direction12cases. Head-only17clears these proxy flags, while head-only29has1Same8and3AB8. No favorable seed selected; even zero flags is not music approval.

Read-only reused source/development regression uses established helpers and same queries as each parent (not fresh blind evaluation). Original19,332-target old task pitch accuracy changes:

| Seed | Scope | Parent → after |
|---|---|---|
|17|head-only|30.29% →22.82%|
|17|pitch-path|30.29% →16.28%|
|29|head-only|30.08% →20.27%|
|29|pitch-path|30.08% →21.04%|

Added5,662-target source pitch also regresses: parent30.41/31.26%to25.61/26.77%for pitch-path. These full-prefix source metrics differ from the fitted16-history181-context statistic; no heldout transfer or aesthetics claim follows. They show measurable regression on the old evaluation task, not proof of one psychological/optimization mechanism.

## Recovery and decision

Independent verification restores all4finals and2actual parents, checks1024optimizer updates, frozen parameter tensors, semantic groups/ceilings and all724source logits against native cache route (maximum probability error7.46e-7, established2e-5tolerance). Model and original inference modules unchanged. Every final and both parent optimizer/RNG packages retained in recoverable archive; logs and read-only regressions preserved.

Not a production candidate by design, no Studio update. The result rules out a categorical "this network cannot represent these examples" explanation. It does not fix the broader goal: fit actual exits while retaining ordinary pitch/timing behavior and stable self-fed continuation. Prior multi-task/PCGrad/branch/replay failures remain evidence; any follow-up must test both fit and retention rather than reporting the97.8%tiny-pool figure as product improvement.
