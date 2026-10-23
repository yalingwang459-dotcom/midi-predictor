# Paired-marker distance experiment — 2026-10-23

Personal noncommercial research only, based on CC BY-NC-SA4.0 Mozart annotations.
No app weights or installer changed. Source attribution: Hentschel, Neuwirth &
Rohrmeier(2021), *The Annotated Mozart Sonatas: Score, harmony, and cadence*,
doi:10.5334/tismir.63; revision5337257a5318711e6302cfe85c3f1a6ade3c6271.
Original notes/annotations and all learned weights remain local/ignored. No
commercial clearance is asserted. The user's temporary personal scope is unchanged.

## What is supervised

Pair explicit opening/closing annotation markers in source order. A shared `}{`
closes an existing interval before opening another. Orphan/nested/ambiguous markers,
unknown timeline positions and intervals crossing a repeat/navigation branch are
quarantined. Never turn ordinary bars, rests or unlabelled regions into phrase truth.
A source closing marker is the precise target, not independently proven musical closure.

Accepted complete intervals:1,047across54movements. The same24,330/5,426/7,504next-note
rows and12/3/3sonata split are retained from v8; note inputs are unchanged. Known
auxiliary targets train21,391/validation4,754/test6,678. Rest remain unknown(-100).
The regression suite covers pairing, shared boundaries, conflicts, nesting, missing
times, repeat branches and isolation of future-derived targets from model inputs.

The label describes the NEXTNOTE's onset distance to its interval's explicit closing
marker, in quarter-note units (not dotted compound-meter beats):
0exactly at marker;1more than0and<=2quarters;2more than2and<=4;3more than4.
At shared boundaries use the ending interval first. This is a future-derived output
supervision label; actual target onset and endpoint never enter the input. Inference
still emits exactly one next-note event and does not receive a known future endpoint.
No claim of global phrase planning or intent inference is implied.

Coverage/counts/source hashes are in `reports/phrase-distance-personal-v9-manifest.json`.
Training classes0/1/2/3counts354/2,653/2,669/15,715. Inverse-square-root class weights,
normalized to mean1, are computed from TRAINONLY and used only in the auxiliary loss.
Unknowns are ignored. This counters imbalance but does not make synthetic boundaries.

## Matched protocol

449,317parameter beat-aware64-note packedGRU plus4class distance output. Same
clean-grid-v3 initialization for note weights; same zero-initialized timing adapter.
Three predeclared seeds42/43/44, with distance coefficient0or0.2. Same architecture,
initialization, batches and four-epoch budget per pair. AdamW0.0003,batch128,clip1;
checkpoint by validation NEXTNOTEpitchNLL, not auxiliary score or test metrics.

The three seeds run in separate processes,1CPUthread each, with distinct output
folders. Every run is retained; shard merge requires all6seed/coefficient combinations,
matching dataset/initial hashes and matching class weights. No test-selected seed.
After training, add per-class known-span confusion and macro recall for interpretation;
those diagnostics never select checkpoints. Most known targets are far from the marker,
so raw distance accuracy must be compared against a majority baseline. Scores on known
spans do not measure detection of unlabelled or arbitrary user-defined boundaries.

```sh
python -m training.phrase_distance_data training/data/cadence-personal-v8 /tmp/mozart-phrase-corpus training/data/phrase-distance-personal-v9
# Run once per seed42/43/44, independently:
python scripts/train-phrase-distance.py --data training/data/phrase-distance-personal-v9 --out training/runs/phrase-distance-personal-v9/seed-42 --init training/runs/interval-note-clean-grid-v3/best.pt --seeds 42 --threads 1
python scripts/merge-phrase-distance-runs.py training/runs/phrase-distance-personal-v9 training/data/phrase-distance-personal-v9 training/reports/phrase-distance-personal-v9-evaluation.json
```

24step feedback diagnostics retain the fixed3prompts and one past-only prompt per
held-out movement. Real score future notes/endpoints are never supplied at inference.
The small18sonata source, candidate melodic role, dropped polyphony/ties and same
composer limit broad claims. No listening, realMaclatency or commercial-readiness
certification follows from this experiment. A classified approach-to-marker output
is not a guarantee of pleasing continuation or an automatic compositional rule.

## Completed results and decision

All6runs completed and merged successfully; each made764updates. On the same7,504
next-note targets, mean pitch accuracy is43.994%without distance supervision and
44.008%with it; movement-macro scores40.546%and40.584%. This is no material next-note
improvement. Prior-round44.3%uses different model initialization/random streams;
only the within-round matched comparison supports an ablation conclusion.

On6,678known-span test targets, always predicting the most frequent far class scores
73.76%accuracy and25.00%macro recall. With auxiliary training, individual seeds score
72.60–73.29%accuracy and24.97–25.31%macro recall. All3models have0%recall on class0
(exactly at the closing marker). Near-marker recalls are also very low. Thus raw73%
is a majority-class failure, not successful learning of approaching an ending. The
train-only inverse-square-root weighting was insufficient in this experiment; do not
hide this by reporting aggregate accuracy alone or by selecting the best seed.

Feedback diagnostics still loop or move in a persistent direction. Seed42 repeats
101/98on K279-2 and60/57on K279-3. Seed43 on K279-1 ends with
79,81,83,85,86,88,90,91,93,95,97,98. No music-quality pass, listening certification,
minimum-Mac measurement or native-app integration was obtained. No candidate is deployed.

Post-training diagnostics were not used to alter checkpoints or choose a seed. All
37,260distance labels were reproduced against the final pairing implementation. A
regression hardening quarantines any measure with both known and unknown marker times;
this mixed case is absent in the source corpus and did not change the trained labels.
129regression tests pass, which verifies implementation checks, not model quality.

The completed objective has failed its intended phase-recognition gate. Keep the
checkpoints and failure report for personal research. Further work must address
phase/task formulation, sampling/class balance and the unverified melodic role,
instead of treating extra epochs on this setup as demonstrated musical progress.
