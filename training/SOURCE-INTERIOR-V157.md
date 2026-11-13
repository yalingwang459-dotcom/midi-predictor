# v157 — causal source-interior next-attack supervision

2026-11-13 (Asia/Shanghai). This continues the authorized research within the current turn after the v156negative result; it is not an installer or a background scheduler. The external task remains exactly one next MIDI attack.

## What changes and why a new control is necessary

Current training only applies a loss to the last query of each observed source window. The new objective also supervises each eligible earlier query using its **own actual source past and its immediate actual next attack**. It is not v113's future2/4/8offset targets from one current query, not a trajectory-quality proxy, not a human phrase label, and not a gold answer attached to a diverged generated history. Those earlier objectives remain failed/mixed references; this does not prove that extra supervision is a new general cure.

The previous relative pitch code rebases every token on the final observed pitch. That is valid for a final query, but would leak a future pitch into an earlier query when reused in a one-pass all-query loss. The new shared model instead uses the first observed pitched token as its code reference. For every supervised pitched query that reference is at or before that query; before the first attack the code is identically zero. The first note is merely a coordinate reference, not an assumed tonic or a rule. Original adjacent intervals, role, written duration, source clock and register inputs remain. Causal attention and unidirectional GRU states expose no future events.

Both NEWarms share this first-observed reference and all-query implementation, with identical parameter tensors/shapes and matched initial states. Therefore cached v154/v156models are contextual references, **not** matched controls for the objective effect. `final_only` trains the original last-query objective in this model; `source_interiors` is the actual objective treatment. Each needs both seeds17/29,256updates: four new runs,1024experimental updates total.

## Source labels and normalization

The next actual pitched token already inside the genuine source window labels an interior query. Its role, written duration and intervening true rest/skip duration remain exact. The last observed attack has no interior target; its external source target is supplied separately by the original supervised row. MIDI zero and null are distinct. Unknown timing would censor that interior label, not create an UNKNOWN or END instruction. Every input is the original genuine observed source prefix; unsupported source chords/ties are still governed by v153admission and do not become synthetic melody lines.

For each row/head, `source_interiors` averages final-query CE with the mean valid interior-query CE when interior queries exist; otherwise it retains final-only CE. Row means then receive the same1,.3,.3,.3head weights. Thus long windows do not multiply a row's loss weight by their number of queries. This deliberately introduces additional true source prefix targets, not additional independent works. Available/used/unsupported query counts are preserved, even for the control where available labels are computed but not used. It is not a source prevalence or aesthetic weighting claim.

Both arms retain original frozen core parameters and learn onlymemory_parameters; v155joint optimization already failed. Same admitted7077BWV1002within-Voice targets/whole-workTRAINassignment, oldprotected splits, source draw schedule32old+32horn+16complete+16BWV1002+16repeat+16Purcell, original half-short requests, timing union, AdamW.001/decay.01/clip1 and original raw physical-MIDI-masked argmax. Neither rejected v155norv156final is a parent. No runtime sampling/ranking/forced turn/repeat ceiling, source retrieval or output repair. No new parameters/heads/latent phrase labels.

## Causality and verification gates

Five new tests pass before the protocol/optimization: future pitch/clock mutation leaves earlier queries exactly invariant; full versus truncated source prefix outputs agree within numerical tolerance; future-feature gradient is zero while past-feature gradient is nonzero with nonzero random code/head weights (not a zero-residual vacuity); real rest/grace/MIDIzero labels are exact; unknown timing and final ENDlabels stay censored; one-attack windows have finite identical loss in both objectives. The tests contain five methods, some covering multiple assertions. Full suite is574tests.

The protocol binds model/test hashes before training. All0/128/256weights/optimizer/RNG are retained with explicit checkpoint architecture metadata. The independent verifier reconstructs interior targets by a forward successor scan (production uses a reverse scan), replays each final128optimizer segment to bit-exact model/optimizer tensors and selected real/cold96outputs. Counts include many overlapping source prefixes and cannot be advertised as a million new pieces or unique notes.

Both seeds/all30reused real-prefix96/32and15fixedcold96cases are evaluated, along with oldvalidation and newTRAINsource fit. Report same24/cycles/directional24/endpoint contact/coverage and duration/pause variety together. No musicality approval, untouched cross-style generalization or minimum-Mac full-request latency certificate follows from these tests. Existing Studio/backend/installer stays unchanged. Results and decision are in `reports/source-interior-v157-{training,paired,verification}.json`.

## Completed outcomes

Four new256update runs completed(1024experimental updates), with both seeds and allprescribed milestones retained. Each run has32768source anchor occurrences. There are1045803(seed17)and1047794(seed29)eligible interior source-prefix queries perrun; the final-only control computes these labels but uses0, while the treatment uses them with row-normalized loss. These overlap heavily and are not new independent compositions. Actual query counts are authoritative in the JSON reports. Unknown interior timing exclusions are0in these runs.

|Raw96diagnostic|New matched final-only|Source interiors|
|---|---:|---:|
|Real-prefix same24 /60|10|10|
|Real-prefix cycles /60|18|24|
|Real-prefix directional24 /60|43|38|
|Real-prefix endpoint contact /60|36|26|
|Cold same24 /30|15|0|
|Cold cycles /30|15|0|
|Cold directional24 /30|15|30|
|Cold endpoint contact /30|8|17|
|Real-prefix duration-variety cases /60|40|36|
|Cold duration-variety cases /30|13|17|
|Any positive-wait case, real /60 and cold /30|0 / 0|0 / 0|

All180newtrajectories complete96attacks. Cold repeat/cycle disappearance is real in this fixed assay, but every cold trajectory now has a long stepwise same-direction run, and real-prefix loops remain. This is not a repetition/musicality solution. No model is promoted. The independent verifier reproduces512final-half optimizer updates and16raw96trajectories, using independently reconstructed interior source targets; model and optimizer tensors match bit-exactly.574tests pass. Continue evaluating an actual learned tonal representation under this source-interior objective, with v136octave-code failures explicitly retained as prior art, rather than introducing forbidden output repairs or announcing coldsame24alone as success.
