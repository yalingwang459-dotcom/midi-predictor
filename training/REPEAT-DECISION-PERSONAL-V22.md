# Source-repeat mining and observed-state repeat decision — 2026-10-25

Personal noncommercial research only. Same v16mixed-source restrictions: DCML NC-SA,
POP underlying-song rights not automatically covered by software MITnotice, music21
individual encodings. No raw music/weights redistribution, installer or app update.

## Real examples rather than unreliable long-loop teacher labels

v21found teacher top1still repeats in23/24visited long-run states. This experiment
uses actual source next-note repeat/change targets, no new teacher labels. Rescan ONLY
the80already-TRAINcanonical POP909works with verified source hashes and remove the
128target/work cap for this mining pass. Keep identical overlap-component, boundary,
rest, duration, meter and causal cropping checks. Select observed same-pitch run>=2,
including both actual continued-repeat and changed-note targets. Do not alter notes
or manufacture long runs. Deduplicate source song+target time against prepared train
examples. No validation/test work or aliases are reclassified into training.

Include original3,405repeat-context examples from all styles plus3,214new clean POP
examples =6,619repeat pool (classical406,pop5,574,traditional639). No new works.
Main22,249training rows and validation/test remain unchanged. Extra mining is POPonly;
the conditional pool is not an unbiased sample of music. Metadata/source hashes in
`reports/repeat-decision-data-v22.json`, actual rows in ignored data directory.

| Observed run at least | Pool targets | Actual next repeats | Actual next changes |
| --- | --- | --- | --- |
| 2 | 6,619 | 2,424 | 4,195 |
| 4 | 909 | 363 | 546 |
| 8 | 30 | 11 | 19 |
| 16 | 2 | 1 | 1 |

Nested thresholds overlap. Long-run ending coverage improves at>=8(from6to19),
but>=16still only one ending. Counts are prepared targets, not all possible music.
`make_rows` now accepts `maximum=None`; default128behavior remains unchanged.

## Learned repeat/change decision

Frozen corresponding v20selected student per seed42/43/44, all450,607original
parameters fixed and base dropout always eval. Add136→32Tanh→1MLP (4,417parameters),
zero final weight/bias, so initial note scores EXACTLYreproduce the parent. Total
455,024parameters. Compare identically sized/initialized heads:

- hidden_only: original128GRUhidden features plus eight zeros;
- explicit_state: same hidden features plus eight observed causal values: log run
  length, log run elapsed quarters, last duration, last rest, bar phase, phase sine/
  cosine and recent8note pitch contour. Run elapsed includes internal rests and
  excludes the rest before the run. Ignore padding and never use future target input.

MLPoutput corrects only the repeat-pitch (interval0,index127) logit. The binary
repeat-vs-change log odds is original repeat logit minus logsumexp(all other pitches),
plus correction. This explicitly separates how much probability to give repetition
from the old model's ranking among nonrepeat pitches. That nonrepeat ranking and all
rhythm/velocity heads remain fixed. At inference all valid pitches remain legal;
there is NOhard repeat cap, logit penalty based on a hand-coded threshold, or sampler.
This is a small learned calibration model, not a full new composition planner or
newly trained nonrepeat pitch predictor.

Train only the decision head with binary CEon96main rows (32/style) plus0.5×CEon48
repeat-pool rows (16/style), preserving actual label proportions within each style
rather than artificially balancing repeat/change classes. Both arms get identical
sample order and8epochs×104updates=832updates,lr0.001,AdamWdecay0.01,clip1. Cache
frozen original hidden states/log odds once/seed; no trainable features are cached.
Per run79,872main draws (26,624/style) and39,936repeat-pool draws (13,312/style),
with replacement, not new examples. Frozen base cannot be forgotten, but changes
to repeat scores can still worsen classical validation, so retention gates remain.

Same validation classical piano ANDquartet NLLanchors (+1e-6), macro-style NLLchoice,
and unchanged epoch0fallback. Save last states separately, never choose by test.
Test6,553and fixed8×24fully self-fed event rollouts are unchanged and already inspected
in previous research. NOloop guard in evaluation. Conditional repeat diagnostics,
all seeds, and unselected final states also reported. No listening, minimum-Mac
latency or commercial certification. No user installer until broader work is ready.

## Completed results

All six runs completed. Selected epochs hidden_only0/0/0; explicit_state0/0/1.
Most updated head states fail classical validation retention or do not improve macro
NLL; no gates were relaxed. No selected model solves pop:428: all six still generate
24consecutive pitch77notes. The unselected final models also fail to solve it (five
have24, hidden_onlyseed44has23); reporting the final state does not hide success.

| Selected arm | Macro pitch accuracy | Self-fed same-pitch rate | False repeat on actual changes | Genuine repeat recall | Repeat Brier |
| --- | --- | --- | --- | --- | --- |
| hidden_only/unchanged parent | 34.208% | 16.667% | 66.124% | 84.676% | 0.208777 |
| explicit_state | 34.185% | 16.667% | 65.309% | 83.893% | 0.208089 |

Explicit features slightly shift repeat/change calibration; this is not a validated
quality improvement. Legitimate-repeat recall drops and selected global pitch accuracy
slightly regresses. Unselected last-state macro pitch means hidden_only34.206%,
explicit34.322%, with same-pitch12.319%and12.500%; those states are not selected,
not evidence of successful recovery. The fixed long-loop case remains unresolved.

The experiment adds real data and a learned causal decision but does not establish
that this small correction learns useful long-horizon recovery. Prepared>=16repeat
ending targets remain scarce, and nonrepeat-pitch ranking/phrase planning is unchanged.
These are limitations, not proven exclusive causes. Do not promote a candidate or
claim a trained musical solution. Full results:
`reports/repeat-decision-personal-v22-evaluation.json`.

All198Python tests passed: zero-initialized preservation, padding-aware observed
features, frozen base/gradient separation, unchanged nonrepeat score ranking and
rhythm, defaultcap retention and uncapped causal target extraction. Code tests are
not music-quality evidence. Research weights/data stay ignored, no installer made.
