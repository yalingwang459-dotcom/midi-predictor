# Pitch-only exposure and behavior supervision — 2026-10-24

Actual matched training completed. Temporary personal/noncommercial experiment on the
same frozen mixed-source v12dataset. Rights/attribution remain in v11/v12records;
NC-SA/MITsoftware-notice/individual-encoding material is not commercially cleared.
No new sources, installer, native backend or deployed app weights were introduced.
Checkpoints remain ignored under `training/runs/exposure-personal-v13/seed-*`.

## Objective, without invented music structure

Add repeat2class, motion4class and rhythmic-change4class training heads to the shared
GRU. Motion means static/same-direction/reversal/no-prior-direction, computed from
past motion and the true next interval. Rhythm is duration-changed plus2times
gap-changed. These labels reweight information already in the next-note event; they
are not new teacher expertise, motive boundaries, phrase endings or compositional laws.
The initial commentary's proposed "motive ending" target was explicitly corrected
before training because no reliable such annotations exist for the mixed repertoire.

Compare exposure probability0(control) with0.25. Both arms have the same architecture,
initialization,0.1mean behavior auxiliary loss and note-event objective. On a selected
eligible TRAINcontext, predict its LASTobserved pitch from the preceding context only,
with that final event removed. Substitute the model's predicted pitch and update the
last interval feature and current target interval. Preserve the absolute original
next-note target pitch; no out-of-range MIDI target is fabricated. Contexts with only
one observed note are never emptied.

Known observed timing/duration/velocity remain teacher-forced in the synthetic context.
Thus this is pitch-only denoising/exposure augmentation, not full event autoregressive
training and not a uniquely correct musical answer to every modified melody. It does
not generate a phrase and then truncate it. Inference still returns exactly one note.
No true future onset or endpoint enters a model input.

Prefix prediction is no-grad/eval-mode and restores the previous training mode.
Main-batch and exposure RNGs are independent. Prefix inference consumes no dropout RNG,
so paired arms retain the same main batch order/dropout random-stream consumption.
Validation and test are never corrupted or resampled.

## Fixed protocol

Three fixed seeds42/43/44, two arms each,3additional epochs per arm,lr0.0001,AdamW,
batch96balanced across the same3repertoires,clip1,1CPUthread per shard. Warm-start
from each matching v12selected checkpoint; optimizer moments are newly initialized.
450,607parameters including unused old distance head and new behavior heads. Same
validation classical-piano/quartet NLLretention gates and macro-style NLLselection,
with unchanged epoch0as a candidate. No test-selected weight or seed.312updates/arm,
29,952training presentations. Models only supervise the source's one next event.

Attempted pitch replacements by seed:7,087/7,040/7,199; ACTUALchanged contexts:
4,387/4,217/4,429. Replacing a pitch with the same predicted value is not counted as
new augmentation. These are synthetic inputs, not additional real music or works.
All6runs and unselected3epoch states are retained; neither a lower loss nor a fresh
checkpoint is labelled an app-ready musical model.

```sh
# Run independently for42/43/44with matching v12weights:
python scripts/train-exposure-note.py --data training/data/cross-style-replay-personal-v12 --out training/runs/exposure-personal-v13/seed-42 --init training/runs/cross-style-replay-personal-v12/seed-42/best.pt --seed 42
python scripts/merge-exposure-runs.py training/runs/exposure-personal-v13 training/data/cross-style-replay-personal-v12 training/reports/cross-style-replay-personal-v12-evaluation.json training/reports/exposure-personal-v13-evaluation.json
```

## Completed results

All arms reproduce the v12selected note metrics before training, proving the frozen
baseline comparison. The coefficient0arms select epoch0for all3seeds. Exposure0.25
selects epoch3for seed42and epoch0for seeds43/44. Training occurred in every arm,
but most newly trained weights were not selected by the predefined validation rule.

| Selected weights,3seed mean | Control | Pitch-only exposure |
| --- | ---: | ---: |
|Classical pitch accuracy|32.84%|32.77%|
|Pop pitch accuracy|27.31%|27.46%|
|Traditional pitch accuracy|37.57%|38.02%|
|Equal-style pitch accuracy|32.574%|32.752%|
|Generated same-pitch transition rate, fixed feedback prompts|20.29%|20.83%|

The selected accuracy difference is small and does not establish musical improvement.
All3selected exposure variants still repeat77on pop:428. Other prompts retain long
scale runs and two-note cycles. Same-pitch repetition can be legitimate in music;
these diagnostics do not ban repetition, but they fail to demonstrate the requested
reduction in degenerate feedback behavior. No listening or quality pass is claimed.

Separately, posthoc tests of unselected final3epoch weights average33.045%control
versus32.904%exposure. These are diagnostic, not promoted because test accuracy is
higher: validation selection remains fixed. Do not hide rejected states or reinterpret
the selected-weight number as universal benefit from exposure augmentation.

Full report `reports/exposure-personal-v13-evaluation.json` includes all six runs,
selected/unselected note metrics and generated continuations. Code tests cover prefix
isolation, unchanged absolute targets, unchanged timing, original-data immutability,
mode/RNGrestoration, minimum-context handling and output-equivalence with auxiliary
heads enabled.151tests pass; this validates code checks, not music quality.

Decision: no app candidate. The old GUI/weights remain unchanged. Repeated small
auxiliary objectives have not resolved the source-data/melodic-role, phrase intent,
limited repertoire and greedy feedback issues. More training steps on this setup
must not be described as having learned dependable musical composition. No minimum-
Macend-to-end latency or future commercial authorization is established here.
