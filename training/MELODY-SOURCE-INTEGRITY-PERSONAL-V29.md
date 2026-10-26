# Melody source integrity audit and TRAIN-only preparation v29

This step audits data and repairs source preprocessing. It does not train, replace desktop weights, certify musicality, or produce an installer.

## Source-backed findings

The v16 dataset contains 22,249 TRAIN, 3,295 validation and 6,553 test examples. All 80 TRAIN pop works replay exactly from their hash-verified explicit MELODY tracks under the historical quantization policy. This is not evidence that the model learned good melody.

* No current cross-style row retains human phrase/cadence targets. Rest >2 quarters and navigation/meter/tempo boundaries are structural resets, not verified musical phrase segmentation. A context limit of 64 notes / approximately 26 quarters is not a phrase label.
* 61 of 80 TRAIN pop MIDI files declare 1/4, while their workbook metadata has different beat grouping. Do not silently substitute 4/4 or invent downbeat alignment. These remain unresolved input annotations.
* Before the 128-target cap, these same 80 pop works contain 21,787 eligible next-note targets; 10,116 (46.43%) were retained. Earlier notes remain in each retained context; the cap omits supervision positions, not necessarily observed melody context. Expanding targets does not create new independent songs or human phrase labels.
* TRAIN folk data contains 41 rows whose distinct fine-grid source attacks round into overlapping 24-tick events. Example folk:174 attacks at 27.5, 27.5277778 and 27.5555556 quarters cannot all be represented independently at this resolution. Do not shift them or combine them into a chord.
* Folk metric phases have jumps larger than the one-tick rounding tolerance, because ABC contains underfull/split bars without explicit pickup/end padding. Example folk:65 has adjacent 4/4-tagged measures spanning 2.5 and 1.5 quarters, each previously reset to phase zero. The intended phase is not proved by that metadata.
* Explicit score ties are already stripped/merged; Mozart tie-containing measures were excluded. No evidence here establishes that all same-pitch attacks are accidental tie splits. Real separate attacks must stay separate.

Audit all original splits for observables, but reprocess only TRAIN folk works. Holdout annotations are not used to choose a repair or move works between partitions. The known pop:428 problem remains a previously inspected test example, not TRAIN material.

## Implemented fixes

`single_note_training.samples` now rejects a sample if quantization would make its observed events or target overlap. Historical reconstruction can opt into `reject_quantized_overlap=False`; audit source replay explicitly uses that historical mode. Separate notes are never silently moved or merged.

`cross_style_data.score_material` now requires a bar's actual duration plus explicitly declared left/right padding to match its declared metric duration. An unsupported bar adds reset boundaries and has no trusted phase. It is excluded from usable supervised contexts rather than assigning a fabricated beat. Explicit pickup padding is respected. Historical reconstruction can request `strict_metric_bars=False`.

This is conservative quarantine, not restoration of the intended notation: 297 ambiguous bars occur across 78 TRAIN folk works, including potentially legitimate pickups whose parser metadata does not establish the phase. All 80 folk works retain usable examples. Coverage/context length decreases, which could harm training; this must be measured rather than called a quality improvement.

## Prepared research dataset

Run `scripts/audit-melody-data.py` for the original audit and `scripts/repair-melody-training-data.py` for the repaired dataset. Both validate source/data hashes and refuse unexpected reconstruction or a nonempty output directory.

Output: ignored `training/data/source-integrity-personal-v29`.

* TRAIN: 21,384 rows; folk 6,373 → 5,508, all other repertoires unchanged.
* Repaired TRAIN quantized-overlap rows: 0 across all domains.
* Repaired folk phase-step residuals: all 91,738 checked transitions have zero error.
* Folk median observed context length: 31 → 16 notes. This is a material cost of quarantine, not proof of better phrase learning.
* Validation/test files are byte-identical to v16; old holdout metric ambiguities remain. This is not a freshly cleaned benchmark.
* New manifest hash: `d95e36c63c1e65199db7669146653eeded6c4feeb4fcadcff440fe19cd196209`.

Full reports: `training/reports/melody-data-audit-v29.json` and `training/reports/melody-training-repair-v29.json`. No musical phrases were invented, no pop header was rewritten, and no inference-time repetition rule was added. The changes do not establish a causal explanation for the model's repeating-note collapse.

238 Python tests pass. Six source-integrity tests cover tie merging versus distinct attacks, structural rest resets, sub-grid collisions, unverified partial bars, and explicitly padded pickups. No Mac latency, listening or trained-model improvement has been measured in this step. Sources retain their personal research/commercial-use limitations.
