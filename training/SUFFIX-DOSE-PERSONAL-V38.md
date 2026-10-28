# Suffix augmentation dose with full-context rehearsal v38

Preregistered before training results. Personal noncommercial research only. v37's75%requested short-context training improved native1-input behavior but lost full-context validation retention; selected models stayed unchangedepoch0. Test whether lower short-context dose improves this tradeoff without output penalties.

Seeds42/43/44, each warm from the SAME v35absolute-final weights as v37 (not v37's declined final). Four paired arms: full, short25, short50, short75. Per-example draw one uniform integer0..11with the same independent context RNG in all arms. For dose threshold0/3/6/9, draws below threshold request1/4/16notes by integer modulo3; other draws request64. Thus each short length gets dose/3, remainder full-context rehearsal. Actual naturally shorter histories remain short. Shared source batch/sample/global dropout streams, all parameters trainable, source-only pitchCE+.25otherheads, balanced96(32/style),4epochs104updates,AdamW1e-4->2e-5,clip1. No preference/repeat loss, generated-label filtering, cap, decoder correction or model-size change. Target/last-pitch equality asserted across legitimate source suffix variants. Full arm should reproduce v37's full weights exactly because context RNG is independent and discarded by full arms.

Full original validation macro pitchNLL chooses checkpoints includingepoch0; retain final separately. No dose or seed picked on test results. Report every arm/seed, full test source-match, native1/2–4validation and all8reused24-event raw diagnostic prompts including equal-pitch and alternating runs. Same-pitch and alternating rates are not musicality scores. Any partial short-input gain with persistent raw-loop failure is not a complete fix. Native1validation comprises152rows/30works, reused and not fresh independent evaluation. Dataset rights/generalization/POP metric limitations unchanged.

Status: completed; no promotion. No Studio update, daily scheduler, installer or Mac latency certification. Scripts train-suffix-dose.py and merge-suffix-dose.py.


## Completed results

All12runs completed4epochs x104updates=4,992updates,479,232main-source row draws (not unique examples). Initial dataset/checkpoint hashes retained. All3seeds' selected AND final full-control parameters reproduce v37bit-for-bit, not merely close scalar metrics. Request accounting totals39,936/arm/seed; realized request fractions and checkpoint SHA256are in the integrity report. Target and last-pitch invariance assertions execute for every source variant.

| Dose / checkpoint | Selected epochs42/43/44 | Macro test source pitch match | Native1validation source match | Native1repeat top1 | Native1NLL | Worst touching same / alternating |
|---|---|---:|---:|---:|---:|---|
|0%selected|0/4/4|29.9043%|18.4211%|55.7018%|2.6748|23/19|
|25%selected|0/4/4|29.7485%|18.2018%|52.4123%|2.6570|23/19|
|50%selected|0/4/4|29.7587%|18.8596%|46.9298%|2.6480|23/19|
|75%selected|0/0/0|29.8073%|16.8860%|55.7018%|2.6642|23/17|
|0%final|4/4/4|29.9441%|17.5439%|55.0439%|2.6783|21/19|
|25%final|4/4/4|29.7767%|17.3246%|50.2193%|2.6529|21/19|
|50%final|4/4/4|29.7521%|18.8596%|41.4474%|2.6399|19/19|
|75%final|4/4/4|29.7228%|19.2982%|36.8421%|2.6310|21/19|

Interpretation: lower-dose augmentation partially reduces the native1-input repetition preference while retaining some validation-selected trained models in seeds43/44. Nevertheless, seed42still selects unchangedepoch0at all doses, and75%selects unchangedepoch0for allseeds. Do not claim selected75%contains trained short-context gains. Relative to final full control,50%final reduces top1repeat13.5965percentage points and increases native1source match1.3158points, but macro test source match drops0.1920points and raw degeneration persists. These descriptive findings do not establish robust source-match improvement or musical quality. Native1baseline12.5%is not a target repetition rate: argmax frequency is not probability calibration, and legitimate source repetition remains intact. All152native1rows/30works are reused across seeds, not456independent cases.

Both lower-dose selected arms still have23touching same-pitch attacks in fixed raw tests. Even the50%final arm has19touching identical attacks and19touching alternating attacks.75%final in this matched rerun differs from v37suffix because the random mapping/suffix requests differ; only the full-control path is claimed bit-exact across experiments. All doses have the same mapping withinv38, so dose comparison remains paired. No dose or seed was promoted from test outcomes.

Decision: dose adjustment alone is not a complete fix; do not keep sweeping doses as though this guarantees meaningful free continuation. Preserve the partial short-context learning result and investigate a different model/data hypothesis under a matched protocol. This study does not uniquely prove a capacity, annotation, or greedy-decoding cause. No runtime repeat penalty/cap, installed model, Studio update or installer changed.

Verification: training and merge execute end-to-end for allseeds; audit-suffix-dose-integrity.py verifies identical full-model tensors, initial hashes/data identity, and all12sampling accounts; scripts compile and git diff whitespace checks pass. Original255model/helper unit tests previously passed; no runtime/helper API changed in this script-only experiment. Reports suffix-dose-personal-v38-evaluation.json and suffix-dose-personal-v38-integrity.json retain allseeds, selected/final paths, timing, structural runs and request counts. Existing reused-holdout/source-rights and Mac/listening limitations remain.
