# Noncommercial personal cadence experiment — 2026-10-23

User clarified temporary personal use and asked to continue. This isolated experiment
uses the previously read-only Mozart candidate under its noncommercial scope.
It does not amend the commercial clearance of any app model. No installer or deployed
weights are modified. NC-SA checkpoints and generated dataset stay in ignored local
`training/runs/cadence-personal-v8` and `training/data/cadence-personal-v8` respectively.
No raw notes or annotation TSVs are redistributed in the application repository.

Source: DCMLab/mozart_piano_sonatas, revision5337257a5318711e6302cfe85c3f1a6ade3c6271.
License CC BY-NC-SA4.0. Attribution: Hentschel, J., Neuwirth, M., & Rohrmeier, M.(2021),
*The Annotated Mozart Sonatas: Score, harmony, and cadence*, doi:10.5334/tismir.63.
The trained candidates are not commercially cleared; no automatic legal conclusion
about licensing of learned parameters is asserted. Reassess before any commercial use.

## Data preparation

Only staff1voice1 events are considered, as an explicit candidate, not a verified lead
melody. Entire overlapping chord components are dropped, never reduced to a top note.
Entire measures containing selected-voice ties are omitted to prevent removing a tied
chord member from leaving an arbitrary untied member as a fake solo note. Grace,
nonpositive/over4beat and cross-bar notes are omitted. Meter and repeat/navigation
boundaries reset context. Alternative-ending unknown timeline positions stay excluded.
All54,642known selected-voice absolute/local positions were independently checked:
0mismatches. Extraction now rejects mismatches. Musical-role review remains outstanding.

Notes use quarter units at24ticks, real logical metric onset `mn_onset`, up to64past
notes with the causal26-quarter crop from temporal-v3. Only preceding-note timing
is input. Fixed velocity80 means this data does not teach expressive dynamics.

Exactly coinciding next-note source `(mc,mc_onset)` positions receive human cadence
and phrase-marker auxiliary targets. Conflicting/absent labels become ignore-index-100.
No missing annotation becomes a negative/non-boundary truth. Targets are explicit
PAC/IAC/HC/DC/ECand `{`/`}`/`}{`classes, not inferred from double bars or chord roots.
Thus annotated-position classification is measurable, but general boundary detection
is not established by this task. Future labels never enter inference inputs.

Split entire sonatas:12train,3validation,3test, all movements of a sonata stay together.
The54movements are not54independent compositions. Sample counts24,330/5,426/7,504;
known cadence targets383/76/138; phrase-marker targets547/94/186.
Full per-work accounting/source hashes: `reports/cadence-personal-v8-manifest.json`.
The split has not been changed using test outcomes.

## Matched training

449,833parameters: beat-aware packed2-layer128GRU,4note-event output heads, plus
5-class cadence and3-class phrase-mark heads. Runtime returns one note only.
Three fixed seeds42/43/44, each with auxiliary coefficient0 or0.2; same architecture,
initial weights and training budget within each pair. Four epochs, batch128,
AdamW0.0003, gradient clip1. Main loss sums four next-event cross-entropies;
auxiliary loss averages available annotated-field losses. Checkpoint selected by
validation next-pitch NLL, never test accuracy. All six runs are reported.
Initialization is the CC0clean-grid-v3 note checkpoint; auxiliary/beat parameters are
initialized identically within matched pairs. This is not training a commercial model.

```sh
python -m training.cadence_research_data /tmp/mozart-phrase-corpus training/data/cadence-personal-v8
python scripts/train-cadence-personal.py --data training/data/cadence-personal-v8 --out training/runs/cadence-personal-v8 --init training/runs/interval-note-clean-grid-v3/best.pt
```

Evaluation uses chunked batches to bound memory, next-note accuracy/loss, marked-row
annotation classification,3fixed24step feedback prompts and a fixed past-only prompt
from every held-out movement. No real future notes are fed into continuations.
The original-pretrained reference is a posthoc diagnostic, not a checkpoint selection
criterion. Previous29%results used different works and targets and cannot be directly
compared to this Mozart-only test. No listening or minimum-Mac certification is claimed.

## Completed results

All6runs completed; each made764optimizer updates. Same7,504held-out notes:

| Method | Mean pitch accuracy | Movement-macro mean |
| --- | --- | --- |
|Original pretrained reference|35.71%|33.34%|
|Continued, auxiliary0|44.28%|40.69%|
|Continued, auxiliary0.2|44.27%|40.83%|

The larger Mozart training corpus improves single-step prediction in this setting,
but manual annotation auxiliary supervision does not show a consistent added benefit.
Do not compare these44%figures directly to the prior29%on a different test corpus.
The original reference was evaluated after training for context, never for selection.

Marked-row cadence classification with auxiliary training ranges57.97–65.94%, but
that is not boundary detection. Phrase-marker classification ranges58.06–62.37%.
Marked-row majority baselines are42.75%and49.46%, respectively. These are
posthoc descriptive class counts, not test-selected training adjustments.
Raw class imbalance and marked-only coverage must be considered; do not call these
figures cadence-location accuracy or proof of compositional understanding.

Source-prompt feedback remains problematic. Seed42 on K279-1 ends with
79,81,83,85,86,88,90,91,93,95,96,98; on K279-2 it alternates101/98 repeatedly;
on K279-3 it ascends chromatically78through89. Some other seeds produce less rigid
runs, but no listening or musical-quality pass is claimed. Retain the6candidates
for personal research and do not replace desktop weights.

Full raw logs, all seeds, marked-label counts and24step diagnostics:
`reports/cadence-personal-v8-evaluation.json`. The posthoc original-reference annotation
heads were untrained/random and have no useful classification interpretation.

Next unresolved objective: learn approaching/ending a verified phrase, rather than
only classify marker types where annotations already exist. That requires carefully
validated complete phrase spans; treating all unmarked notes as negatives would be
an unsupported shortcut. No such span-distance objective has been implemented here.
