# v102: training-only continuation association

This experiment tests a different learning signal, not a new decoding rule. Each prediction still consumes only the observed past and emits one next attack. The auxiliary task associates the past with eight actual subsequent attacks from the same original score line. It neither retrieves a phrase nor passes future notes into inference.

## Frozen comparison

- Both v99 seeds (17 and 29), at cumulative update 1024, are independently deserialized with their core optimizer moments. The same deterministic corpus schedule resumes at update 1025.
- Two arms per seed: original next-attack loss; original loss plus 0.1 times source-future association loss. Temperature 0.1. Added budget 512 updates each; all fixed checkpoints 1024, 1280 and 1536 are reported. No checkpoint or seed is selected on validation.
- Both arms have the same 1960-parameter linear auxiliary projection. The original inference core has 29090 parameters; total training model has 31050. The projection never participates in ordinary prediction.
- Data, splits, source archives, original feature allowlists, four original prediction heads, batch size, AdamW settings, clipping and raw greedy decoding remain those of v99. Physical MIDI limits remain the only pitch mask.
- 5837 training rows have eight complete contiguous source attacks. Tail rows without eight attacks do not receive auxiliary labels, and are not padded. Links may not cross original lines or works. Training-only mean/std normalize the fixed future descriptors.
- Each future attack contributes transposition-invariant relative pitch, adjacent interval, written duration, intervening rest/skip duration, and grace role. Descriptors are detached labels. A batch-local multi-positive contrastive loss treats exactly matching future signatures as positives.

## Interpretation limits

Nonmatching source continuations are association negatives, **not** a claim that they are bad or impossible music. Many musically valid alternatives to an original continuation exist. This task may reward source association without improving generation. Neither its loss nor source next-note accuracy establishes musicality. The narrow, score-derived corpus and the up-to-64-event core context remain limitations. This experiment does not change the underlying architecture, add a musicality classifier, or certify a compositional rule system.

The same 21 cases per seed generate 96 raw attacks, including self-generated prefixes. Same-pitch runs, periods 2–8, MIDI boundary attacks, and held-out source accuracy are reported for every milestone. Passing structural checks would still require listening evaluation; failing them prevents promotion.

## Audit and preservation

Every new checkpoint retains model weights, optimizer state, Torch RNG and protocol, with SHA256 checks. Audits check both arms' sampling schedules, exact original baseline metrics, saved weights against checkpoint tensors, and core optimizer counters. A separate verifier reloads all eight new snapshots and replays three fixed cases each.

An initial run was interrupted after discovering that loading the optimizer once outside the arm loop could share same-device optimizer tensor state. Its partial outputs and original runner are preserved in `research-archives/continuation-association-v102-aborted-shared-optimizer/`, excluded from results. The formal run deserializes a fresh checkpoint inside each arm and asserts every initial core step is 1024. The final audit asserts the exact expected core and auxiliary counters independently.

Reproduce with the research Python environment:

```bash
python scripts/train-continuation-association-v102.py
python scripts/audit-continuation-association-v102.py
python scripts/verify-continuation-association-v102.py
python -m unittest discover -s training/tests
```

The training runner refuses to overwrite its archive directory. Existing installed Studio and its weights are unchanged. These snapshots are research artifacts, not a release or an approval of musical quality. Source licensing and prior personal-research scope remain unchanged.

## Results

Every entry uses 42 raw trajectories (two seeds, 21 cases each); milestone 1024 is the same restored baseline. Cycle counts include repeated pitch patterns of periods 2–8, at least three full repetitions.

| Cumulative updates | Objective | ≥24 same pitches | Pitch-cycle cases | MIDI-boundary attacks | Mean held-out pitch accuracy |
|---|---|---:|---:|---:|---:|
| 1024 | next_only | 13/42 | 35/42 | 0 | 25.49% |
| 1024 | association | 13/42 | 35/42 | 0 | 25.49% |
| 1280 | next_only | 12/42 | 33/42 | 7 | 25.79% |
| 1280 | association | 12/42 | 33/42 | 24 | 25.64% |
| 1536 | next_only | 14/42 | 28/42 | 0 | 25.85% |
| 1536 | association | 16/42 | 32/42 | 10 | 26.00% |

The final association arm is worse on long same-pitch runs (16 vs 14 cases) and cycles (32 vs 28), despite similar held-out next-pitch accuracy. No stable generation improvement was demonstrated. Neither arm meets the raw-rollout gate; no promotion or listening claim is made. In particular, the transient seed-17 improvement at 1280 is not selected as a success.

The matched trial contains 2048 new optimizer updates. The audit verifies eight model/optimizer snapshots and both sampling schedules; all 412 training tests pass. See the separate verification report for saved-weight replay results.
