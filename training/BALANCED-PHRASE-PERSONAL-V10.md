# Balanced auxiliary phrase-distance experiment — 2026-10-23

Temporary personal/noncommercial research, not an app update or commercial clearance.
Same NC-SA Mozart source and attribution as v8/v9: Hentschel, Neuwirth & Rohrmeier(2021),
*The Annotated Mozart Sonatas: Score, harmony, and cadence*, doi:10.5334/tismir.63;
source revision5337257a5318711e6302cfe85c3f1a6ade3c6271. No raw data or learned weights
are redistributed in the app repository. Weights remain under ignored research runs.

## Candidate-source audit

The frozen37,260sample windows were checked against all known positive-duration,
nongrace source events in staff1voice1, including long-note blockers and ties before
filtering. Original overlapping connected components are marked in their entirety.
No extracted window contains one of those source chord-component members, and none
has a quantized overlap between its context and target notes. This rules out those
two extraction bugs on this dataset; it does not identify the voice as a verified
melody or establish its musical quality. No arpeggios/scales were removed based on
an unsupported claim that they are not music.

`reports/melody-candidate-audit-v10.json` records checksums and counts. Regression
tests include long-note blockers, intact single-voice runs and whole-component flags.
The underlying note data/split is unchanged for this training round.

## Sampling change

Keep natural NEXTNOTEtraining batches of128 unchanged. Add a separate64sample
auxiliary batch with16rows from each known distance class, sampled WITHREPLACEMENT
from TRAINONLY. Unknown(-100) rows are not auxiliary candidates. Main and auxiliary
sampling have separate seeded generators; auxiliary sampling never consumes the
main-order generator or the global random state. No validation/test resampling.

This addresses the prior majority-class failure directly without changing the target
note distribution. Repetition of rare samples is not new music:354closing-marker
train examples are replayed, and overfitting remains possible. Both control and
auxiliary variants execute the additional forward pass, even when coefficient0,
so their dropout RNG consumption is matched. Auxiliary loss is unweighted cross-entropy
on the class-balanced batch; do not also apply inverse-frequency weights.

Fixed3seeds42/43/44, coefficient0/0.2,4epochs,AdamW0.0003,batch128main+64auxiliary,
1thread per seed process, validation NEXTNOTENLLcheckpoint selection. Same449,317
parameter model and clean-grid-v3 initialization as v9. Each run makes764updates
and presents12,224auxiliary samples PERCLASS, with replacement. All6runs retained.
Full test labels and the original37,260sample split are unchanged.

```sh
python scripts/audit-melody-candidates.py training/data/phrase-distance-personal-v9 /tmp/mozart-phrase-corpus training/reports/melody-candidate-audit-v10.json
# Independently run one shard per seed42/43/44:
python scripts/train-balanced-phrase.py --data training/data/phrase-distance-personal-v9 --out training/runs/balanced-phrase-personal-v10/seed-42 --init training/runs/interval-note-clean-grid-v3/best.pt --seeds 42 --threads 1
python scripts/merge-phrase-distance-runs.py training/runs/balanced-phrase-personal-v10 training/data/phrase-distance-personal-v9 training/reports/balanced-phrase-personal-v10-evaluation.json
```

Evaluation reports next-note accuracy, movement macro, known-span distance confusion,
per-class precision/recall/F1, and past-only24step feedback continuations. Always-far
baseline has73.76%raw distance accuracy,25%macro recall and0ending recall. Do not
claim success from raw accuracy. A model that calls everything an ending would also
need to be rejected; ending precision and F1are therefore reported. All phase metrics
are limited to accepted annotated spans, not arbitrary unlabelled user music.

Still unverified: actual lead-melody role, musical quality under listening, low-endMac
end-to-end latency, arbitrary phrase-intent inference and commercial readiness.
No next-note event sees an actual future ending or target onset as input. One note
is returned at inference; the auxiliary task is not a generated phrase or controller.

## Completed results

All6runs completed. Same7,504next-note targets:

| Method | Mean pitch accuracy | Movement macro | Known-span distance macro recall |
| --- | --- | --- | --- |
|Matched control, coefficient0|44.314%|40.548%|25.034%|
|Balanced auxiliary, coefficient0.2|44.439%|40.736%|36.130%|

The balanced objective improves class coverage but not next-note prediction materially.
Auxiliary ending-class recall is68.5–73.2%, while ending precision is only4.38–4.92%
and F1is8.24–9.17%. Thus it has moved from always-far collapse toward excessive false
ending predictions. Do not present recall as usable closure recognition. Raw distance
accuracy falls to23.48–27.90%because evaluation remains naturally distributed.
No statistical or musical-quality certification is claimed from these few works.

Feedback remains defective: seed43 on K279-1 repeats63,64,66,64; seed44 on K279-3
alternates71/74. Source prompts in other runs still climb/descend persistently.
No app deployment or installer is justified by these results.

## Validation-only score gate

To check whether high ending-score predictions could be useful, use validation only
to select a threshold with>=50%precision and>=10predictions, maximizing true-positive
coverage; no test-selected threshold or seed. Ties cannot be split. This gate design
follows inspected exploratory failures and is not untouched confirmation. Scores are
raw balanced-training softmax values, not calibrated musical probabilities.

All3seeds have NOqualifying validation threshold among4,754known-span examples with
67actual endings. The resulting gate abstains; it does not achieve perfect precision
by making zero calls. Precision is undefined, recall0. Held-out known spans also get
zero gate calls. This demonstrates that simply raising a score threshold did not
make this model usable under the stated criterion. Unknown/unlabelled regions were
never treated as tested negative examples.

Artifacts: `reports/balanced-phrase-personal-v10-evaluation.json`,
`reports/balanced-phrase-end-gate-v10.json`, and melody audit above. Reproduce gate:

```sh
python scripts/calibrate-phrase-end-gate.py training/runs/balanced-phrase-personal-v10 training/data/phrase-distance-personal-v9 training/reports/balanced-phrase-end-gate-v10.json
```

Decision: keep all6weights as isolated personal research candidates, not app updates.
The source-overlap/quantization audit passed, but true melodic role has not been
independently heard/adjudicated. Balanced sampling alone and a simple confidence gate
have not solved phrase behavior. Reconsider task formulation and independently verified
melodic supervision before repeating this setup as a claimed quality improvement.
