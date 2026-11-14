# v182 visible-current proof / v183 matched input trial

2026-11-14. Same isolated Op.50TRAIN-only sandbox:851queries, no independent heldout/cross-style estimate or global admission. v125targeted repeat/exit replay already has mixed costs and is cited in the frozen protocol; this trial does NOTreintroduce quotas, penalties, binary exit gates or output repair.

## Observed cue and causal contract

The source has192ABAcontexts,71genuine Bcontinuations and121other-pitch exits.16exact three-pitch groups contain BOTHsuccessor types, so they cannot justify a universal exit rule. First-head written durations overlap strongly: continuations have36quarter/22sixth-quarter cases; exits have54quarter/22sixth-quarter cases, among other durations. Counts are descriptive, not compositional labels or a proven causal feature.

Earlier prototypes conservatively masked current duration to avoid using future tied totals. `visible_current_note.py` tests restoring ONLYthe current first written-head duration and its same-timestep outgoing-tie mark. For partial tied observations, local duration is not the later total. Completed past remains canonicalized; current partial/complete observations intentionally contain different knowledge. This is an editing/visible-score contract, not a live note-on-with-unknown-length interface.

BOTHarms pad two zero GRUinput columns and AdamW moments,33→35input; the treatment injects localduration/tieflag into CURRENTqueries only. Completed-past new columns stayzero. Current future-total columns31:33remain masked; they must not be confused with newly appended columns33:35. Old generic 'mask last2columns' helpers are not compatible with this model. Legacy window forward is explicitly rejected; callers must use typed queries/cache.

v182quick preflight checks13sourceprefixes/seed BEFOREtraining. Full proof checks851physically cut sourceprefixes PERseed against all-source queries and incremental cache with nonzero probe columns. Current-total/future-metadata gradients remainzero while observed-current metadata gradient is nonzero. Probe weights change only in verification objects, never saved parents.

## Matched actual optimization

Two seeds17/29restore corresponding v180persistent1280model/AdamW/RNG; both arms share identical expanded initial state/moments, source-ID schedule, targets, five-head loss, clipping and256updates1280→1536. Four×256=1,024NEWupdates. No current-info label/pitch successor is copied onto generated states. Generated flat notes expose their OWNpredicted duration as localduration and tieflagfalse; seed partial ties remain explicit. This adds an observation, not a forced pitch/timing policy.

| Across seeds | Zero-query-info control | Visible current cue |
|---|---:|---:|
| Same-source TRAIN pitch accuracy |80.38%|80.85%|
| Exact source exits/121, seeds17/29 |85/80|85/81|
| Genuine extensions retained of71, seeds17/29 |69,71|69,71|
| Alternating-two-pitch cycle8by96 |14/20|13/20|
| Alternating-two-pitch cycle8by160 |15/20|15/20|
| Complete160attacks |18/20|17/20|
| Invalid raw pitch stops |2/20|3/20|
| Same24by160 |0/20|0/20|
| Generated→generated overlap rate |104/3018=3.45%|111/2984=3.72%|
| Silence/onset-head conflict rate |246/3018=8.15%|235/2984=7.88%|

Genuine alternations are retained, but fitted exits improve only one net model-position and free loops do not improve. Early stops are failures, not solved cases. Source TRAINaccuracy and small timing differences cannot establish musicality/generalization. NO_PROMOTION. This rejects the tested hypothesis as a solution, not the general value of note-length information.

Field connection audit: control new columns remain exactlyzero, treatment norms are nonzero. At fixed treatment weights, disabling the new query info changes source pitch argmax9/10times per851positions. All3,007treatment raw generated decisions replay;77own-generated-prefix checks match native full recomputation within2e-6, using only their own predicted metadata, not original score successors.

Five new unit tests cover future tied-total independence, correct gradient masks, observable metadata effects, cache equivalence and legacy API rejection.650unittest tests pass. Four1408→1536optimizer replays verify512steps bit-exact, final states/metrics and all40raw160histories reproduce. Completed invocation performs0newupdates. All1408/1536model/AdamW/RNG snapshots, source/protocol reports and raw failures are preserved in `reports/visible-current-v182*.json`, `visible-current-v183*.json` and corresponding research archives.

No Studio/backend/installer/background-job changes, no commercial/generalization/latency/musicity certification. Further work should use independently separated repertoire and trajectory-level evaluation rather than treating improved fitting of this one work as solved music.
