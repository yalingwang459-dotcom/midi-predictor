# Short-horizon auxiliary supervision — 2026-10-23

Actual training experiment; no installer, desktop integration or deployed weights change.

## Objective

Train a shared beat-aware64-note GRU on the actual next-note event, plus optional
auxiliary outputs for the2nd/3rd/4th upcoming performed pitches relative to the last
observed pitch. At runtime discard those extra outputs and return exactly one note.
This is short-horizon self-supervision, not a human-annotated phrase boundary, cadence,
classical-rule checker or planner. The input never contains future notes or target timing.

`future_labels` follows exact `(work, performed onset)` successor links in the audited
samples. At each link, the previous source pitch must equal the preceding target pitch.
Missing successors, resets and removed notes stop the chain; labels never jump them.
Same-onset ambiguous successor mappings reject the experiment rather than guessing.
Out-of-scope/missing targets remain ignore-index-100, not fabricated completions.
Known train labels:3,477second notes,3,269third notes,3,084fourth notes, out of3,726rows.

The48-work3,726/855/513split, source hashes, meter/beat metadata and causal context
crop are identical to temporal-v3. Adapted data attribution remains in
`reports/HUMAN-HARMONY-ATTRIBUTION.md`. No extra source or human feedback was added.

## Matched protocol

Three fixed seeds42/43/44. Each trains two models with identical initialization and
architecture: future coefficient0 versus0.2. Both use64past notes and observed beat,
pretrained clean-grid-v3 note weights and a zero-initialized timing projection.
Auxiliary heads exist in both models. Twelve epochs, batch64, AdamW0.0003, clip1;
main loss sums four next-event field cross-entropies. Auxiliary loss is the mean
cross-entropy over available future horizons, multiplied by0.2. Select checkpoint by
validation next-pitch NLL. No test-selected seed, coefficient or checkpoint.

```sh
python scripts/train-lookahead-note.py --data training/data/temporal-note-v3-causal --out training/runs/lookahead-note-v4 --init training/runs/interval-note-clean-grid-v3/best.pt
```

The base temporal model now optionally returns its shared hidden state to the training
subclass. Ordinary output is unchanged, and tests verify enabling auxiliary output does
not change the next-note prediction. Tests also verify future target changes leave the
current input unchanged and reset/missing-note boundaries stop supervision links.

Evaluation includes all seeds, same513test notes, per-work macro scores, three fixed
24-step feedback prompts and one actual-source past-only prompt per held-out work.
Source-prompt selection is fixed and no real future score notes enter feedback inference.
Repetition statistics alone do not prove musical quality. These are reused exploratory
works, not an untouched benchmark; no listening or minimum-Mac certification is claimed.

Checkpoints stay in ignored `training/runs/lookahead-note-v4`; the full evaluation is
recorded in `reports/lookahead-note-v4-evaluation.json` when training completes.

## Completed results and decision

All6runs completed,547,486parameters each,708updates/run. On the same513targets,
mean next-pitch accuracy is28.07% without future supervision and29.37% with it;
work-macro means29.87% and31.09%. This is a modest exploratory improvement, not a
statistical or musical-quality certification. The prior temporal experiment's29.24%
is close to29.37%; different auxiliary-head initialization changes random-stream
consumption, so do not present that cross-experiment difference as a breakthrough.
The within-experiment matched control is the relevant comparison.

True-source feedback still fails: seed43 gives twelve repeated71s on *Abendbild*,
alternates68/67 on *Ferne*, and repeats76 on *Die Wiese*. Other seeds retain long
descending runs or short repeated figures. Thus the user's horizontal-music complaint
remains unresolved. Keep all6checkpoints as research candidates; do not deploy.

Future-pitch supervision is not equivalent to a learned phrase ending, tension/release
plan or user-preference objective. Those remain unimplemented. Better single-step
accuracy does not justify shipping a model that still loops when its own output is fed
back. No installer is generated and no existing app weight is replaced.
