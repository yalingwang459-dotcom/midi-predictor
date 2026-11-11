# v126: residual repeated-note onset and genuine source coverage

Read-only diagnosis of every fixed-final v125model: both arms, both seeds, all30prefixes and all96generated attacks (120cases/11520decisions). Also inspect the guaranteed first32actual source attacks per prefix (3840source-fed decisions). No optimizer step, changed weight, runtime correction or Studio update. The old/v112 data are reused regression; Boismortier Op40 remains unused.

## Remaining failures are heterogeneous

All four targeted same24cases are in seed17; targeted seed29has zero on this reused roster. Both seeds remain mandatory, with no favorable-seed selection.

| Case index | Status vs paired control | Repeated MIDI pitch | First attack of eventual24run | Confirmation attack | First pitch mismatch within32 | First rhythm mismatch within32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | Persistent | 46 | 47 | 70 | 1 | 1 |
| 23 | Persistent | 78 | 11 | 34 | 5 | 2 |
| 26 | Persistent | 69 | 4 | 27 | 1 | 1 |
| 29 | Introduced | 72 | 1 | 24 | 1 | 1 |

The mismatch columns compare actual source pitches and source roles/durations/intervening waits only within32attacks, not all96. For example, case5's eventual run begins at47; no ground-truth next note is invented for that generated state. No exact score-copy target is inferred for arbitrary generated prefixes.

The introduced case29has just **one** observed equal-pitch attack at the initial prefix. It immediately selects another72with probability59.76%, then continues. The actual first source target is75. The uniform control also misses that target (chooses70), so this is not a previously correct exact note becoming wrong: the harmful change is a new persistent repeating trajectory. Merely strengthening training contexts that already have3equal attacks cannot directly cover this initial source decision.

Other run starts involve actual motion into a new pitch, rather than an already-high repeat count: case23moves76→78at11; case26moves71→69at4; case5moves48→46at47. At confirmation, current observed equal-attack counts are23,23,23,24respectively. Their pitch-repeat probabilities are61.8%,60.2%,62.7%,56.9%; these are softmax values on generated contexts, not calibrated correctness or aesthetic confidence. The repeated pitches are inside the common TRAIN reference36..93, far from the physical0/127boundary. No F5-specific repair or global repetition cap addresses this heterogeneity.

## Partial support is not an equivalent learned context

The protocol fixes suffix lengths4/8/16 and three literal model-feature projections: all9features; first8excluding register; first3(adjacent interval, role, log written duration) excluding clock/register. Preserve actual incoming interval features, including the first row of a suffix. Therefore an8-row suffix is not exactly the same statistic as8equal pitches. Exact float32 full input identity also includes sequence length and integer physical anchor.

At confirmation, three residual cases(23/26/29) have an8-row motion-only suffix matching exactly three source positions. All are Kopprasch Op6Study40positions294–296, all genuine next-repeat targets, and none belongs to v125's old141targeted pool. Case5has no8-row motion-only match at that point. Four-row motion-only suffixes can have both real repeat and exit targets. Those partial component matches do **not** equate the full64event contexts, justify a generated-state label or prove that Study40causes the failures. No source successor is copied into generation.

The independently recomputed TRAIN coverage is:

| Observed equal tail | Old repeat/exit | Horn repeat/exit | Complete repeat/exit |
| --- | ---: | ---: | ---: |
| At least3attacks | 70/71 | 65/37 | 0/6 |
| At least4attacks | 18/52 | 34/30 | 0/0 |
| At least8attacks | 0/0 | 4/0 | 0/0 |
| At least16attacks | 0/0 | 0/0 | 0/0 |

These are overlapping source positions, not independent pieces. The long-tail exit coverage gap is a previously known limitation (see v114and v123), now connected to current residual contexts; it is not newly discovered or a demonstrated sole cause. v115–v117alreadytested ENDlearning and did not solve repetition, so do not repeat that direction as if untested. Legitimate Study40repetitions and source endings are preserved.

## Concrete next replay candidates, without new labels

`prepare-repeat-replay-pool-v126.py` packages **all249existing TRAIN-union positions** with observed equal tail>=3: old141+horn102+complete6, totaling135true continued repeats and114true exits. The threshold is inherited from the earlier TRAIN-only audit; no generated suffix, heldout target, failure index, composer preference or class quota selects these rows. Every original row and target is preserved with record/cohort identity and SHA. These are not249newworks, additional independent music or a newly trained model.

The candidate pool broadens the narrow old141coverage, but does not supply any true exit after8equal attacks and does not address case29's first-decision regression. It has no chosen exposure weights or training outcome. Future candidate selection must remain TRAIN-only, with matched cohort exposure and whole-work grouping. No runtime lookup, extra penalty or forced-turn target is authorized by the suffix audit.

## Verification and preservation

478unit tests pass, including future-event noninterference, causal rest placement and64event cropping. Independent verification runs **all120original-decoder96continuations**, checks every11520actual input tensor against reconstructed pre-decision contexts, verifies all pitch/rhythm modes and stored probabilities, and reproduces3840source-fed modes. Independent tensor-byte source indexing reconstructs every queried suffix/full-input support count. A separate source-notation pass verifies all120pitch/rhythm mismatch positions,11520motion states, concrete source witnesses, all249candidate rows and cohort coverage counts.

Full traces are losslessly compressed with an uncompressed SHA; protocol, summary, both verification reports, candidate pool and logs are retained. Source/new/old weights are unchanged. No commercial/latency/musicality approval or installer follows from passing these checks.

## Next gate

Review the expanded249source candidates as a data-coverage change, while keeping the first-decision regression and long-tail exit gap explicit. Any subsequent training comparison must freeze both seeds, normal replay and all checkpoints before evaluating reused regressions; do not silently substitute candidate source labels for generated states or select the successful seed. A source-data expansion should seek complete, verifiable voices with real repeated-note exits and preserve their continued-repeat examples, rather than fabricate a rule saying to exit after a fixed count. These choices remain hypotheses, not an established cure.
