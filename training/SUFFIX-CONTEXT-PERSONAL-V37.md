# Suffix-context supervision v37

Preregistered before training results, personal research only. v36 establishes dependence on context and a native1-note validation top1repeat prediction rate53–57%versus source12.5%(152rows/30works), not proof that every repeated prediction is wrong or that a rule must prohibit repeats. Argmax frequency is not probability calibration. TRAIN contains1,412native1-note rows of21,384(6.60%), not missing all short contexts. Many correct non-repeat targets can be distributed among alternatives while repeat remains the mode; audit is a hypothesis generator, not proof of causal undertraining.

Train full-history source-CE versus legitimate suffix-context augmentation. Each seed42/43/44warms from its own v35absolute-final weights with new optimizer.4epochs104updates, balanced96(32/style), pitchCE+.25otherheads, AdamW1e-4->2e-5,clip1. Full arm requests64past notes; suffix arm per-example requests1/4/16/64uniformly with actual shorter histories left naturally short. Both use the same sample RNG/main dropout schedule and draw context choices (control discards them). Preserve target pitch relative to unchanged last note, source duration/gap/velocity, and observed timing. Existing feature API resets first boundary interval/gap as in inference. Assert all targets and last pitches match variants. All genuine source same-pitch targets retained; no generated rejection, repeat penalty, cap, output scorer, fabricated melody, or preference objective.

Select original full-validation macro pitchNLL includingepoch0. Report selected and final separately, native short-context validation metrics, and all8fixed24-event raw test continuations. No early seed/epoch selection based on short/repetition results; those reused test cases are not fresh musicality evidence. Requested context counts include cases naturally shorter than requested. Reject long-context regression or moved loop as a complete solution. No Studio update, installer or Mac latency certification; unchanged302,050parameter inference architecture.

Status: completed; no promotion. Script scripts/train-suffix-context.py. Source rights remain personal noncommercial scope only.


## Completed results

All6runs completed416updates each,2,496total. Source variants assert identical targets/last pitches for every TRAIN row. No repeat target was removed or penalized. Report both selected and final rather than presenting an unchanged selected model as newly learned improvement.

| Arm/version | Selected epochs42/43/44 | Macro test pitch match | Native1validation source match | Native1repeat top1 | Native1pitch NLL | Worst touching same/alternating |
|---|---|---:|---:|---:|---:|---|
| Full selected |0/4/4|29.9043%|18.4211%|55.7018%|2.6748|23/19|
| Full final |4/4/4|29.9441%|17.5439%|55.0439%|2.6783|21/19|
| Suffix selected |0/0/0|29.8073%|16.8860%|55.7018%|2.6642|23/17|
| Suffix final |4/4/4|29.5907%|19.2982%|35.5263%|2.6308|20/19|

Native1validation source-repeat baseline12.5%,152rows/30works shared across seeds; not456independent contexts. Final suffix reduces top1repeat predictions19.5176percentage points versus matched final full control, and source pitch match improves1.7544points. This is a genuine source-supervised behavioral change without output rules, but not musical-quality evidence or a complete fix. Original full-validation selection rejects every trained suffix checkpoint in favor of unchangedepoch0. Its final macro test source match is0.3534percentage points below final full control, and long touching repetitions/two-pitch alternations remain. Do not deploy final suffix or imply selected suffix weights contain these short-input gains.

Conclusion: legitimate short-context augmentation offers partial native1input improvement at this dose (75%requested contexts shorter than64), with inadequate full-context retention and persistent raw-rollout degeneration. A later dose-controlled mix with more full-context rehearsal is a testable direction, not a demonstrated remedy; do not simply train longer or add hard repeat limits. Prior dataset/holdout/source-rights limitations remain. No model was installed or installer generated.

Reports: training/reports/suffix-context-personal-v37-evaluation.json includes all seeds, requested context counts, selected/final scores and all8timed generated paths each. Scripts train-suffix-context.py and merge-suffix-context.py compile and run end-to-end; input-invariance assertions pass. Existing255tests passed after the latest model-helper changes; this experiment changes only research scripts/data presentation, not deployed model/runtime APIs.
