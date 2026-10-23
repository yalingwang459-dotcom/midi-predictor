# Observed beat and longer context experiment — 2026-10-23

Research only. No desktop weights or installer changes.

## Data and causality

Use the same48 usable vocal works and the same3,726/855/513 targets as multimeter-v2.
Source score/analysis attribution stays in `reports/HUMAN-HARMONY-ATTRIBUTION.md`.
Each row now has up to64 preceding notes and a matching observed meter/phase per note.
Phase uses the source measure offset and pickup padding, in24ticks per quarter note.
No target onset, target duration, future key/harmony or phrase endpoint becomes input.

Token windows are bounded to32quarter notes. To reserve the maximum legal2-beat next
rest plus4-beat next duration, crop old history using only the last observed note end
and a26-quarter past horizon. The target's actual duration cannot change the crop.
Initial development data used a target-dependent crop; its run was stopped and discarded.
All reported training uses regenerated causal data in `temporal-note-v3-causal`.

Mean context notes train16.36/validation25.87/test23.39. Longer-than16 contexts:
1,644train,443validation,362test. Maxima57/64/38. Three ablations share exact target rows.
No source label is invented as phrase position. These are not long-form composition labels.

## Model and fixed protocol

448,801 parameters, pretrained2-layer128GRU and note output heads. Optional meter/phase
embeddings add a zero-initialized projection into the note embeddings. Padding is removed
with packed sequences, so padded notes never alter the recurrent state. Therefore compare
against the new matched16-note control, not old padding behavior as a causal claim.

Three fixed seeds42/43/44, each trained in3conditions:16notes/no beat,64notes/no beat,
64notes/observed beat. All start from the clean-grid-v3 checkpoint. AdamW0.0003,
batch64,12epochs, note-field cross-entropies, no harmony auxiliary loss, no pitch-rule
penalty. Select checkpoint by validation pitch NLL. Report all seeds, not best test seed.

```sh
python -m training.human_harmony_data /tmp/when-in-rome-corpus training/reports/human-harmony-inventory.json training/data/temporal-note-v3-causal --all-meters --context-notes 64
python scripts/train-temporal-note.py --data training/data/temporal-note-v3-causal --out training/runs/temporal-note-v3-causal --init training/runs/interval-note-clean-grid-v3/best.pt
```

Diagnostics:24self-fed notes from3fixed prompts with explicit4/4 phase, plus one
fixed past-only prompt per held-out work (first with>=20past notes, otherwise longest).
Source-prompt continuations retain the last observed meter and compute generated onsets
from generated note duration/rest. They never read the score's actual future notes.
Repetition statistics are diagnostics, not proof that any repeated pattern is bad music.

These are exploratory reused works; no untouched benchmark, listening validation,
minimum-Mac memory/latency certification, or integrated desktop inference is claimed.
The beat adapter is not an implemented phrase/planning objective. Full raw results
and aggregate measurements are stored with the report; no candidate is deployed.

## Observed results

Means of3seeds on the same513test targets:

| Input | Pitch accuracy | Work-macro pitch accuracy | Duration accuracy |
| --- | --- | --- | --- |
|16notes, no explicit beat|26.71%|29.04%|59.26%|
|64notes, no explicit beat|28.07%|29.37%|58.80%|
|64notes plus observed beat|29.24%|30.40%|61.73%|

Pitch NLLs respectively2.3335/2.3273/2.3308: accuracy improves, but likelihood does
not improve uniformly. No statistical-significance or broad generalization claim is
made from five reused test works. The previously reported27.7% used a different
padding implementation; this table's matched control is the meaningful ablation.

Source-prompt diagnostics were added after training, without any checkpoint selection.
They still show persistent descent, repeated four-note figures or near-constant pitch.
For example seed44's beat model continues *Abendbild* with
65,64,62,60,59,57,55,54,52,50,49,47 over its final12generated notes. Thus the user's
complaint about horizontal direction remains unresolved even with better single-step
accuracy. No candidate is released. All9trained checkpoints are retained locally.

The next unresolved research question is an explicit phrase/continuation objective
and better representative supervision; merely adding context/beat is insufficient.
