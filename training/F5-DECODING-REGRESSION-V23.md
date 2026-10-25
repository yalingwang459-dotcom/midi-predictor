# F5 loop: diagnosis and selective probability recovery — 2026-10-25

Personal noncommercial research on frozen v20selected students/data. No new weights
trained, source music redistributed, app change or installer. User requested no
installation packages until broader training/validation is ready.

## Actual diagnosis, not another claim that training solved it

Known previously inspected pop:428prompt,20observed notes. Under normal greedy one-note
selection, all three v20students give24consecutive MIDI77(F5) notes. Seed42raw F5
probability rises from26.739%at step1to57.151%at step24as its own choices become
context. Generated durations stay12ticks, gap0, velocity76: not a one-tick duration
or no-time-advance bug. Source MIDIand stored context explicitly declare1/4meter
(id2); beat-disabled and assumed4/4counterfactuals STILLloop in all three seeds.
Do not silently rewrite source meter to4/4or claim these probes establish true meter.

v22trained repeat-score calibration but its evaluation still chose the globally
highest individual pitch. Earlier wording about first making a binary repeat/change
decision described a goal, not that actual selection implementation. Separate
repeat/change argmax is a different objective from highest joint next-pitch score.

## Rejected alternatives preserved in the audit

- Deterministic learned-state contrast: top5next-note candidates, alpha0.6, probability
  versus maximum cosine similarity to past recurrent states. It exits F5for two seeds
  but one becomes a23note C5loop, and seed44keeps24F5. Not a solution. Research
  helper uses temporary GRUhooks with cleanup, SINGLE-THREADonly, not production.
- Pure hierarchical choice: P(repeat)>=0.5chooses repeat, otherwise highest nonrepeat.
  It exits F5but produces short two-note cycles, and genuine-repeat recall on source
  test collapses to2.775–4.111%. Exact-pitch mean~31.83%vs34.21%baseline. Not adopted.
- Blanket learned-probability sampling, T0.85/top_p0.9: no24note loop in192known-case
  trajectories, but source next-pitch matching falls to24.740%and genuine-repeat
  recall27.509%. Not adopted as default replacement for prediction.

These are iterative engineering probes on a known failure, not preregistered new
held-out scientific confirmation. No F5source target is inserted into training.
No claim of musical superiority follows merely from leaving F5.

## Selective probability-recovery candidate

`training/stable_note_sampling.py`: preserve highest model-score selection unless
observed context ends in>=3same pitches. In that condition, sample from the model's
own T0.85/top_p0.9distribution. This is an explicit decoding-policy trigger, NOTa
learned rule or fixed repetition cap. The same pitch remains eligible and can win
again. No F5-specific branch, forced adjacent note, blacklist or rule-generated pitch.

Use SHA256of observed notes/absolute onsets, meter/phase and seed(default0) to choose
a reproducible draw. Identical context/config gives the same suggestion; advancing
cursor changes the draw even when rolling normalized model features repeat. No global
random-state mutation, cloud call, extra model forward or stateful cross-request cache.
Raw model probabilities and weights remain unchanged; tempered/nucleus sampling
weights are a separate selection distribution, not calibrated musical-quality scores.

This candidate trades a small amount of exact-target matching and genuine repetitions
for reduced deterministic trapping. It is not a trained solution or a guarantee that
all repeats are useful. With a single supported pitch it WILLkeep repeating forever;
tests explicitly prove it does not impose a disguised cap.

## Measured outcomes

Three v20weight seeds42/43/44, same known prompt,64sampling seeds each,24accepted
single-note suggestions per trajectory. NOhard loop guard or trained repeat cap.

| Selector | Source macro pitch match | Genuine-repeat recall (all true repeats) | Known-case24same-note trajectories |
| --- | --- | --- | --- |
| Greedy | 34.208% | 47.242% | 3/3deterministic runs |
| Blanket sampling | 24.740% | 27.509% | 0/192 |
| Selective recovery | 33.809% | 42.138% | 0/192 |

Genuine-repeat recall here is over ALLsource repeat targets, not the earlier912
already-repeated-context subset; do not compare directly to its84%metric. Raw model
NLLhas not improved because no weights/probabilities were trained or replaced.

Defaultseed0selective recovery: F5ends after3generated notes in all three models;
longest same-pitch run over the whole24note sequence is7in each. Across64seeds/model,
worst same-pitch run is15/14/15. Thus long repeats STILLexist;0/192is observed finite
regression evidence, not a zero-risk guarantee, independent trials confidence bound
or proof of good music. Four transpositions(-5,-2,+2,+5)×three models/defaultseed0
have longest runs3–10and no24run. These reused/derived probes are not fresh music.

Same eight fixed source prompts/defaultseed0 across3models: no24same-note run in24
trajectories; longest run8. Some short-pattern/alternating loops remain possible.
One-note source matching is0.399percentage points below greedy and genuine-repeat
recall drops5.104points. This cost must be disclosed; not an unconditional improvement.

All metrics/traces/probabilities and failed alternatives:
`reports/f5-decoding-regression-v23.json`. Reproduce main probes using
`scripts/diagnose-f5-decoding.py`; rejected hierarchical probe is separately recorded
with its explicit probability formula. The source test was repeatedly inspected
and directly targeted for this repair, so do not market this as new generalization.

## Status

Keep as a research decoder candidate, not default product replacement. It improves
the specific F5trap in tested trajectories but does not solve learned musicality,
long repeats generally, alternating motifs, or the user's complete quality goal.
No installer or user-Mac change. No hardware latency certification.208Python tests
pass, including deterministic sampling, unchanged RNG/input/raw scores, absolute
cursor dependence, supported MIDIchoices, allowed arbitrary long repeats, hook cleanup,
contrastive alpha0equivalence and invalid parameter rejection.
