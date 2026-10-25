# Real multi-horizon training task, no output policy — 2026-10-25

Personal noncommercial v16mixed-source research. User rejected output fixes; this
changes a learning objective using genuine source notes. No installer/app change.

## Ground-truth future labels without future inputs

Build directed edges only from adjacent note pairs OBSERVEDinside TRAINsource
windows, keyed by source song, actual onset and pitch. No validation/test piece is
used. Chain the next source edges after the original target to obtain actual next2,
next3and next4pitch labels. Stop at missing or ambiguous edge, mask absent targets
with-100, and never bridge an unseen boundary. Strictly increasing source times
prevent cycles. Two ambiguous successor nodes are dropped rather than arbitrarily
choosing one arrangement. Partial/capped source coverage limits available edges.

From22,249training rows:19,348next2labels,18,851next3labels,17,943next4labels. These
overlap existing music, not new independent pieces or fake teacher completions.
Proof: `reports/future-note-label-audit-v26.json`. Source-role/rights limitations and
previously inspected test caveats remain. Do not mistake predicting future LABELS
in training for reading those notes as inference input.

## Matched learning experiment

Start from each corresponding selected v20student42/43/44. Add three auxiliary
128absolute-pitch heads on the existing128hidden representation, but do NOTadd their
scores to the current-note head. All existing weights remain trainable. At inference
only ordinary original heads run and one next note is selected by plain argmax.
There is no repeat counter/threshold, unlikelihood, teacher KL, sampler, pitch ban,
output correction, contrastive selection or hard guard.

Both arms execute the same future-head forward and consume matched main sample/
dropout streams. Main next-pitch CE plus0.25other-event CE; auxiliary average future
CEweight0vs0.5.8epochs×104updates=832,96balanced32/style,lr0.0001AdamWdecay0.01,
clip1. Per run79,872presentations26,624/style with replacement. Future heads never
receive future features, only labels in the loss. Source input tensors unchanged.

Select by unchanged macro-style validation pitchNLL and old piano/quartet validation
retention gates, including unchanged epoch0. No gate relaxation or test-based model
choice. Save unselected last state separately. Same old frozen test6,553and eight
fully self-fed24event prompts; additional event-level F5timing audit records both
selected and final states. No new musical-quality, Mac or commercial certification.

## Completed results

All six runs completed. Both arms selected epoch0in all seeds: original v20outputs
are retained because updated states do not pass the full validation gate. Thus
selected mean accuracy stays34.208%and the selected F5case stays24same notes.

Unselected last-state macro next-pitch accuracy: main-only34.793%, future-task34.740%.
The future objective does not outperform its matched main-only continuation. Per-seed
F5pitch-sequence longest repeats for final states are23/24/24in BOTHarms; event-level
timing is also recorded. No hidden success is suppressed by the selection gate.

This particular genuine future-note auxiliary task/budget has NOTsolved the F5case
and is not promoted. It does not prove all trajectory-learning models fail, but no
result here supports calling it a trained fix. Full selected/final data and generated
events: `reports/future-note-task-personal-v26-evaluation.json`.

224Python tests pass for combined work, including source-boundary/missing-target and
conflicting-edge handling, future-label heads not changing the main output before
training, and auxiliary gradient flow into the real encoder. Code checks are not
music listening evidence. Source data and learned weights stay in ignored local
research folders. No installer generated or sent; no user-Mac modification.
