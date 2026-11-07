# v103: observed adjacent-interval representation

The previous auxiliary source-future association task did not improve raw generation. This experiment changes **only how observed pitch history is encoded**. It does not declare that this encoding is a confirmed cause of failure or add a rule for how melody should move.

## Matched protocol

The control encodes each observed attack as its pitch relative to the last observed attack. That last attack consequently always has pitch index 127. The experimental arm encodes each attack's signed interval from the immediately preceding observed attack: up a major third is 131, down a whole tone 125, and a repeat 127. The first attack in a causal window has no known preceding attack, so uses missing index 255. Silence also has pitch index 255, but a different role embedding. Silence does not discard the preceding attack; grace attacks participate in observed attack order. No future note or older-than-window event determines a feature.

Both representations retain the same relative-pitch information up to a uniform pitch translation (the adjacent intervals can reconstruct relative positions). They offer the GRU different input encodings, not additional music-theory labels. First-attack missingness is an explicit part of the representation change. Timing/role/duration and physical last-pitch anchors are unchanged.

- Exact same 7657 score-derived rows: 5984 training, 1673 validation; work/collection split groups remain separated. Source archives and score sidecars are SHA256 checked.
- Same up-to-64 **notation events** in each observed window, including silence and graces. This is not necessarily 64 notes. The prior v102 document's mistaken 16-note wording has been corrected; the implementation already used 64 events.
- Same 29090-parameter GRU, heads, vocabulary, next-attack objective, batch 128, AdamW lr0.001/weight decay0.01 and gradient clip1. No auxiliary heads or future descriptors.
- Both arms start from identical complete initialization tensors for each seed17/29; each optimizer is fresh and independent. Each arm trains 1024 updates, 4096 actual updates in total.
- Identical fixed shuffled data schedules and source exposures within each seed. Every 204/512/1024 checkpoint is retained and reported; no best seed or milestone selection.
- Anchor controls must reproduce **every model tensor, source metric, and raw trajectory** from the historical v97/v99 checkpoints at all three milestones. They are rerun, not treated as an unmatched old result.
- Same 21 fixed prefixes per seed and 96 raw generated attacks per prefix. At generation, only observed/generated events and their causal clock feed back. Argmax remains unchanged. Only MIDI0–127 physical bounds mask pitch logits; no repeat limit, interval preference, forced turn, copied future phrase, output ranking, retries or rejection.

The unit tests check real signed intervals, transposition invariance, unchanged inputs, rests/graces, first-window missingness, physical endpoints, and no future dependence. Preflight verifies identical target tensors, anchors, clocks, durations, roles and sequence lengths, and exact original anchor rollout replay at three fixed cases. Final verification repeats the nonpitch equality check across all 7657 rows and reloads every new saved model for three fixed raw rollout replays.

## Limits and acceptance

The seven training works remain a narrow source collection; this is not broad classical training or cross-style certification. Original score continuations are supervised examples, not uniquely correct musical answers. Short-cycle/same-note diagnostics identify a failure mode but cannot establish good music. Source next-note accuracy is not an aesthetic score. The fixed reused rollout roster is a regression check, not untouched evidence of generalization; any apparent improvement would require fresh continuations and listening before promotion.

Checkpoint archives retain full model/optimizer/RNG and protocol. The audit verifies all hashes, optimizer counters, schedules, exact historical control checks, and every predeclared milestone. No installed Studio file, production weight, model-routing choice or installer is changed. Source rights remain the previously recorded personal-research scope.

Run with the research Python environment:

```bash
python scripts/train-adjacent-intervals-v103.py
python scripts/audit-adjacent-intervals-v103.py
python scripts/verify-adjacent-intervals-v103.py
python -m unittest discover -s training/tests
```

The runner refuses to overwrite an existing archive directory.

## Results

| Updates | Representation | ≥24 same-pitch cases | Pitch-pattern spans ≥24 attacks | MIDI-boundary cases | Mean held-out pitch accuracy |
|---|---|---:|---:|---:|---:|
| 204 | anchor | 0/42 | 21/42 | 0/42 | 15.15% |
| 204 | adjacent | 0/42 | 21/42 | 38/42 | 19.04% |
| 512 | anchor | 9/42 | 28/42 | 0/42 | 23.46% |
| 512 | adjacent | 1/42 | 25/42 | 12/42 | 21.88% |
| 1024 | anchor | 13/42 | 34/42 | 0/42 | 25.49% |
| 1024 | adjacent | 2/42 | 22/42 | 11/42 | 23.31% |

At the fixed endpoint, adjacent intervals reduce long same-pitch cases from 13 to 2 and persistent-cycle cases from 34 to 22, but introduce boundary visits in 11 cases (control 0). Source-match accuracy also falls. This is a mixed, insufficient result, not a loop or musicality solution. Every raw output is preserved, including the early checkpoints with strong boundary collapse.

A secondary descriptive source-future audit follows exact source attack links for the same 21 prefixes:20 have 96 actual future attacks and one has 77; no tail is padded. None of these source excerpts has a 24-same-pitch run or three full repetitions of a 2–8-attack pitch pattern. This observation does not make short repeats universally invalid. Source futures are audit references only and never used by the prediction path or to select a checkpoint.

All 418 training tests pass; all six historical control checkpoints reproduce exactly. Twelve checkpoint/model/optimizer audits and 36 saved-weight raw replays pass. All 7657 rows have identical targets and nonpitch observed inputs between arms. Studio remains unchanged.
