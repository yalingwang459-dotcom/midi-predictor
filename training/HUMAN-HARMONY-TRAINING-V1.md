# Human-harmony auxiliary training experiment — 2026-10-23

Actual training completed; no deployed model, installer or shipping weights changed.
Checkpoints remain in ignored `training/runs/`. Adapted source analysis supervision is
attributed in `reports/HUMAN-HARMONY-ATTRIBUTION.md`. No new weight license is asserted.

## Method

`HarmonyNoteModel`:444,848 parameters. The same2-layer128-wide GRU predicts the next
note's interval, rest, duration and velocity. Four additional output heads predict
human-analysis key tonic, mode, chord root and quality at the target note's onset.
These are auxiliary training targets only: live inference receives preceding note
features, never human analysis, target onset or future notes. Secondary dominants use
their actual chord root; e.g. V7/V in C has root D, not the global tonic C.
This does not enforce classical counterpoint or learn explicit phrase positions.

Data:1,023 train/84 validation/147 test targets,8/1/1 usable works. No augmentation,
new music, user preference labels or extra phrase annotations were added. Velocity
is a fixed source default; its accuracy is not a musical learning result.

For each fixed seed42/43/44, compare auxiliary coefficient0 and0.2 with identical
initialization, architecture, data and training budget. Loss sums four note-field
cross-entropies, plus0.2 times the mean auxiliary cross-entropy when enabled. Unknown
labels are masked. AdamW, batch64, gradient clipping1, CPU2threads. A checkpoint is
selected by validation pitch NLL; test accuracy never selects a checkpoint or seed.

1. From scratch:30 epochs, learning rate0.001,480updates per run.
2. Continue from clean-grid-v3 baseline:12epochs, learning rate0.0003,192updates/run.

Commands:

```sh
python scripts/train-harmony-note.py --data training/data/human-harmony-vocal-v1 --out training/runs/human-harmony-aux-v1
python scripts/train-harmony-note.py --data training/data/human-harmony-vocal-v1 --out training/runs/human-harmony-aux-continue-v1 --init training/runs/interval-note-clean-grid-v3/best.pt --epochs 12 --lr .0003
```

## Observed results

| Experiment | No auxiliary targets | With auxiliary targets |
| --- | --- | --- |
| Scratch, each of3seeds |20.41%|20.41%|
| Continued, mean of3seeds |25.62%|25.40%|

All percentages refer to the same147 test notes from just one work. The original
pretrained reference scores19.73% here; predicting a repeated pitch scores20.41%.
This reference was evaluated after training for context, not for checkpoint selection.
The continued auxiliary model has no consistent improvement over its matched control.
Both continued variants' motif diagnostics settle into alternating64/67 indefinitely;
scratch variants repeat67. These are24 self-fed predictions per fixed prompt, not
teacher-forced notes. Thus the user's recurrence complaint remains unresolved.
Leap prediction remains0% on19examples; do not call this classical-composition skill.

The test work has been inspected in these exploratory runs. The second stage follows
the first failed experiment: these are not untouched confirmatory results. No confidence
claim can be supported by a one-work test or by treating three seeds as three new works.
No listening or minimum-Mac latency certification was performed.

Full reports:
- `reports/human-harmony-aux-v1-evaluation.json`
- `reports/human-harmony-aux-continue-v1-evaluation.json`

## Decision

Keep these trained models as failed research candidates. Do not replace the app's
weights. Increasing epochs on the same eight works is not evidence of learning more
musical structure. Further progress requires more usable melody data, explicit meter
support and a held-out evaluation that tests recurrence and phrase behavior. Auxiliary
harmony supervision alone did not solve this problem in the measured setup.
