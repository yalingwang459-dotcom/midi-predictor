# Timing feedback and direct pitch-meter ablation, 2026-11-24

Research only. Both new candidates fail. No Studio/backend update, installer, model promotion or scheduled background training. Removing overlap or direct meter input is not demonstrated to solve same-note loops.

## v260: fixed-pitch counterfactual replay

Freeze all four v258final models and every saved F5prefix1/4/12trajectory. At each of24decisions, use only the supplied prefix plus previously accepted events. Keep their pitches fixed and query five observation variants:

- Native actual onsets/durations and4/4.
- Gap replay: replace prior generated onsets by previous known duration plus original-trace predicted wait; keep pitches/durations.
- Half-beat generated grid with4/4.
- Native timing with6/8.
- Half-beat generated grid with6/8.

These are **counterfactual queries on one frozen pitch history**, not five alternative free continuations, corrected user notes or source gold answers. No changed observation is used as a new training label. Native outputs reproduce all original classes. All1440queries independently reconstructed. Local4input support tables cover the current18266TRAINpositions where four past notes exist, not full model-state support or all ancestral training.

All62true four-identical-note contexts with a next target in this current mixture have6/8meter. Exact/rounded6local input signatures are only diagnostics; actual inputs are never rounded. A missing local match is not proof of OODfailure or sole cause; other frozen models leave F5under the same unsupported starting4/4prefix. All selected onset classes in these1440queries have positive current-source target counts, so this assay does not support blaming unused/zero-positive timing vocabulary categories.

For the v258paired17failed prefix12case:

| Observation variant | Same-pitch mode answers /24queries | Mean P(repeat) | Local4exact support /24 | Last-observed overlap queries |
|---|---:|---:|---:|---:|
|Native4/4|24|0.46233|0|7|
|Gap replay4/4|24|0.44085|0|0|
|Half-beat grid4/4|24|0.68726|0|0|
|Native timing6/8|14|0.35893|2|7|
|Half-beat grid6/8|9|0.20810|24|0|

At one step the old model pairs a half-quarter duration with an11/96quarter attack delta, causing overlap. But changing observed timing to eliminate overlap still leaves all24pitch modes at F5. Meter sensitivity is substantial, not proof it is artistically wrong or overfitting: a real meter change can legitimately alter music. Automatically retagging a user's4/4as6/8is not a proposed fix. Source support concentration is a corpus limitation, not a source-lookup inference policy.

## v261: matched two-encoder information ablation

Both arms have separate48-unit GRUs for pitch and timing, sharing embeddings and existing five heads. The timing encoder always sees all36features and supplies role/duration/wait/onset heads. The pitch encoder supplies only pitch. Full-meter control sees all features; pitch-blind treatment zeros ONLYcolumns26:31(sin/cosbar phase, numerator, denominator, logbar length). Pitch intervals, roles, attack deltas, past durations and current visible duration remain available.

Both start from the same v258source_ce parent perseed. Timing encoder/heads copy the original exactly. Pitch encoder copies the parent GRU with meter input columns zeroed in **both arms**. This yields identical initial arms and preserves original timing logits, but **does not preserve the original pitch behavior**. That cost is recorded, not hidden: old-source initial pitch accuracy drops39.74%→13.57%(17) and37.76%→24.29%(29). Original single-encoder parent is retained as an additional strict reference; improvements over the degraded common initialization are not enough.

Both arms:256updates, batch64, identical old/solo/horn sources and true labels, same populated source replay plus four actual matched-source histories, fresh AdamW0.001clip1, common RNGstreams, ordinary source CE only. No context-contrast loss, count cue, source retrieval, synthetic teacher, output penalty, resampling or forced notes.1024total new updates;16384queries perrun. No candidate-specific data schedule or best seed/checkpoint.

Both have44649parameters; full-meter pitch meter-column norms become1.21265/1.17504, blind norms remain0. Zero direct meter sensitivity is **structural information removal**, not learned musicality. Pitch can still respond indirectly in free generation because the full timing branch predicts different subsequent rhythms. Removing useful beat information is an intentional risk; this is a bounded ablation, not a claim that meter should never condition melody. Prior v223gradient handling, v243clock consistency, v245gap contract and v255run cue failures remain separate failed comparisons, not recast cures.

| Raw greedy12prefixes perseed | Full17 | Blind17 | Full29 | Blind29 |
|---|---:|---:|---:|---:|
|Complete24|12|12|12|12|
|Same8 / AB8 generated|0/1|0/0|0/0|0/0|
|Direction12|2|1|2|3|
|Old source pitch accuracy|39.68%|38.24%|37.43%|36.45%|

Both blind candidates fail casewise directional retention and reused development pitch-accuracy retention. Seed17also worsens development CE. Original-parent/own-initial references are retained. A lower aggregate direction count does not erase newly failing individual cases. The original single encoder lacks a matched extra-budget control in this experiment, so no capacity/separation benefit can be causally attributed versus it.

## v262: full source and F5 replay

Evaluate all62real source repeat contexts and same F5prefixes1/4/12for all four models. Primary decoder remains raw five-head argmax with the original delta contract. Separately freeze a full self-fed gap-contract decoder comparison, where next onset=current observed duration plus predicted wait, as in v246. No overlap in that contract is structural, not a learned music gain.24trajectories/576decisions total, all retained.

| Actual source next outcome | Full17 | Blind17 | Full29 | Blind29 |
|---|---:|---:|---:|---:|
|Exit: exact pitch /28|10|10|8|8|
|Exit: incorrectly stays same /28|17|16|12|13|
|Continue: correct repeat /34|29|27|29|23|

Exact exited pitches stay18/56. Incorrectly remaining same stays29/56aggregate, with opposite seed-level changes. Correct genuine continuations fall58/68→50/68. Removing direct meter information therefore harms legitimate source repetition without a robust exit benefit.

In seed17, **both arms and both decoder contracts** produce24additional F5notes after either4or12provided F5notes. The original delta trajectories already have zero overlaps in these cases; gap decoding does not change the24identical outputs. Thus repetition can persist with coherent nonoverlapping timing and without direct pitch-meter features. This does not prove timing never matters or identify the unique cause of all older loops.

Seed29does not show generated Same8in these tests, but prefix4repeats an8-pitch pattern three times across its24outputs, in both arms/contracts. This is a descriptive longer-period pitch pattern, not a universal claim that ostinati are invalid. It also shows why zero Same8/AB8is not a musicality certificate. Blind prefix1produces prolonged descending motion in both seeds. No source/listening quality is inferred from avoiding literal same-pitch runs.

## Verification and decision

v260 independently checks every source frequency/signature, causal intervention and all1440counterfactual queries. v261 independently reconstructs source/pair draws, RNGstates, optimizer256steps/run, original and dual initial/final scores, all48legacy sketches, matched parameter counts and active/zero meter columns. Initial arms agree on all recorded metrics; original timing heads agree in tests. Final states, optimizers/RNG and original parents are in recoverable tar.

v262 independently rebuilds248source queries and24F5trajectories/576decisions, exact classes/events, both decoder geometries and source/pair retention.288trained blind-pitch queries are bit-exact invariant to changing only meter4/4→6/8with all notes held fixed; again this is structural, not a quality pass. Max full/cached selected-probability difference1.25e-6, within the existing2e-5tolerance, with all selected classes/events unchanged.

Fifteen focused tests pass: matched initialization and preserved timing heads, fixed-history pitch invariance while timing retains meter, packed/cached/full agreement, source-query future isolation, retained nonmeter rhythm features, counterfactual future isolation/no trace mutation, and existing selection/runtime checks. Use split_query_histories for this model's training batching; the legacy single-encoder batching helper is not its interface. No Mac latency benchmark, blind-source evaluation, listener approval or installation.

Decision: reject this version. Preserve all negative outcomes and original parents; do not retag user meter, clip timing or suppress repeats to disguise the result. This particular information ablation/budget is not a universal disproof of separate encoders. Further work needs a distinct corpus/model/generalization hypothesis and matched controls, not another claim that a timing cleanup or feature mask alone solves learned musical development.
