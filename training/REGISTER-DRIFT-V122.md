# v122: separate pitch drift from same-note and timing failures

Read-only diagnostic of all four fixed v121 models. No optimizer updates, new weights, runtime policy, installer or Studio update. The permanently reserved Boismortier Op40 collection remains unused. Old/v112 results are reused regression, not untouched listening or musicality approval.

## What was measured

Before loading model weights, `register-drift-v122-protocol.json` fixed all four models, all30 v112 prefixes, native96 traces and32-attack privileged source-timing scaffolds. Native all-four-head argmax traces reproduce the archived v121 events exactly. Per step we record unmasked and physical-MIDI-masked pitch modes, removed probability mass, expected masked interval, register departure and displacement. No generation is stopped at a diagnostic boundary.

For the scaffold, each step uses the actual source's observed roles, durations, silence and meter/phase, while replacing only previously generated attack pitches. Adjacent interval/register features are recomputed from these modified observed tokens. The next source pitch never enters the scaffold input. Source timing becomes available by consulting the original continuation: this is privileged future information, a diagnostic intervention, **not a deployable predictor or a source-retrieval solution**. It changes the whole rhythmic scaffold rather than proving one specific duration head causes a failure.

A separate source-fed32 diagnostic keeps actual pitches as well and records hypothetical pointwise modes. Those modes are not a generated continuation. The exact true source32 references are also retained. All source contexts/targets stay evaluation-only; none enter training or a fitted threshold.

## All fixed models

Each cell counts cases out of30. “Directional24” means at least24 consecutive generated attacks moving in one direction by one/two semitones, not a judgment that every second is inappropriate. MIDI distances do not encode note spelling or harmonic function.

| Seed/arm | Native96 same24 | Native96 directional24 | Hits0/127 | Leaves common source register | Scaffold32 same24 | Scaffold32 directional24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17/control | 5 | 11 | 6 | 12 | 5 | 6 |
| 17/expanded | 4 | 22 | 15 | 25 | 3 | 11 |
| 29/control | 4 | 22 | 18 | 25 | 4 | 9 |
| 29/expanded | 3 | 26 | 21 | 26 | 3 | 16 |

The common source-register reference is36..93, obtained only from the full union of old/horn/new TRAIN observed and target pitches. It is a descriptive comparison, never an inference range restriction. Control's original source range is narrower; the common union deliberately gives both arms the same reference. Candidate/source admission bounds are not stylistic tessitura labels.

Native32 directional24 counts are8,11,12,20 respectively. None of the native32 or scaffold32 cases reaches0/127, yet persistent directional runs and same-note failures already occur. Privileged source timing alters pitch sequences in25,25,26,24 cases respectively, but does not remove the failure classes: expanded scaffold32 still has27/60 directional24 and6/60same24, versus native32 expanded31/60 and7/60. Thus timing matters, but simply supplying original rhythm is not sufficient here. This is not proof of one unique cause or an optimal musical duration policy.

All16 native same24 cases across the four fixed models have no0/127 hit and **no step where the physical mask changes the winning pitch class**. Their repeated argmax decisions cannot be explained as the decoder forcing a repeated boundary pitch. This does not imply removing the physical bounds would improve other cases. In the96 stress horizon, physical masking changes some other modes; all such steps and pre-first-boundary diagnostics are retained. Pre-boundary directional24 counts remain11,22,22,26; source-following reflections at a bound do not explain the earlier sustained motion.

The true source32 references have0/30same24,0/30persistent24cycles and0/30directional24. They are valid references for these specific prefixes, not a universal rule forbidding scales or short repeats.

## TRAIN source contour and exposure audit

`audit-source-contours-v122.py` reads only real TRAIN observed prefixes and next targets; no neural models or invented quality labels. It reconstructs every actual v121 batch schedule and verifies their hashes. Source rows and repeated training exposures are counted separately, with complete work/cohort identity.

After an observed tail of at least8 same-direction one/two-semitone intervals, the new4533-position cohort contains17 overlapping source positions:7 continue with another such step,10 move oppositely. It has no observed tail of at least16 such intervals. Existing old TRAIN has13 such8-tail positions; horn TRAIN has232, including163 continuing by another step,65 reversing,1 repeating pitch and3 continuing by a larger interval. These are source-position counts, not17/232 independent works or absolute composition rules. Silence does not erase the preceding observed attack; grace pitches remain genuine observed attacks.

BWV1013 constitutes3782/4533 (83.4%) of the candidate cohort; the two accompanied song leads together contribute226/4533 (5.0%). v121 was row-frequency sampling with a25% expansion supplement, not a broad work-balanced repertoire experiment. The audit does not establish that one work/composer causes drift or authorize relabeling legitimate scales, reweighting selected by heldout outcomes, or imposing a fixed turning point.

## Verification, failures and preserved evidence

472 unit tests pass, including rejection of future pitch injection, source silence replacement and out-of-range pitches; source contexts remain unmodified and clocks are preserved. Independent verification reconstructs all3840 scaffold pitch modes and3840 source-fed modes from source tokens without the intervention helper. All120 native traces agree with v121;12 cold original-decoder96 replays pass. All11520 native conditional distributions are checked with independently rebuilt contexts, including raw/masked modes and predicted role/duration/wait.

The first trace pass omitted wait fields from the derived true-reference diagnostic events and raised KeyError. Source events and predictions were not changed; the real source intervening waits were added to that derived event schema. The failure code/log are preserved. A batched conditional verifier then observed a maximum1.71661376953125e-05 difference in expected interval from floating-point batching, above its1e-5 scalar tolerance. Every batched and single-context argmax agrees. Conditional probability moments are now independently checked in the original single-context execution shape at the unchanged1e-5 tolerance; batched argmax invariance and the maximum batching difference are also reported. No source/model selection, predictions or tolerances were changed to pass a failure.

Scripts, source/weight hashes, all cases, protocol and verification reports are committed. First-pass failures and final logs are under `training/research-archives/register-drift-v122/`. No success in musicality, same-note resolution or minimum-MacBook500ms latency is claimed.

## Next gate

Before another training run, compare the fixed models' TRAIN-source turn/continue predictions against these real next-target categories, separating cohort and observed motion length. This can determine whether turning is already poorly learned on genuine source contexts or mainly lost after generated contexts diverge. It must not become a hand-coded forced-turn decoder. Review prior failed count baselines, history readout, width expansion and future-attack objectives before declaring a proposed learning change new. Preserve both seeds, all negative results, unsupported-source quarantines and evaluation reservations.
