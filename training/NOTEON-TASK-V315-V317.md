# v315–v317: known next-NoteOn task and new pitch-head training

2026-11-26. Research only; no Studio promotion. Different task interfaces require matched parent controls.

## v315 native ordering audit (zero training)

Original parent, identical110frozen raw-clock/full-state inputs,24generated pairs each. Compare IPVT with IVPT, all128pitches/maxpoly1 and unchanged weights. IVPT conditions pitch on a newly sampled positive velocity before pitch, but not on next time or gold velocity. All2640onset pitch contexts per order are checked against the expected causal embeddings. Instrument/pitch/velocity/time ordering also changes RNG assignment; this is not a weights-only or identically drawn-note comparison.

| Native order | Primary80 Same4 / Same8 / alternating8 | Short30 Same4 / Same8 / alternating8 |
|---|---|---|
| IPVT | 11 / 2 / 3 | 5 / 0 / 1 |
| IVPT | 5 / 0 / 0 | 3 / 2 / 0 |

IVPT reduces primary-suite loops but introduces two short-suite Same8 failures. It is not accepted as a fix. All2640IPVTpairs match the historical baseline exactly. An independent verifier checks all5280pairs/flags and regenerates192selected pairs exactly; other5088pairs are not independently regenerated. These are sampler diagnostics, not new weight updates or musicality certification.

## v316 causal task features and failed baseline

Specify a pitch-completion task: the next event is NoteOn on piano1; its velocity is copied from the last observed attack. Pitch remains predicted over all128notes. Parent on/off timing remains generated. No gold next velocity/time enters pitch conditioning, no repeated-pitch ban or reroll. Source histories use1/2/3/4/8/16notes with first onset0. Native inputs also start at0 and retain continuous full feedback; the longer-history robustness question is explicitly evaluated rather than hidden by a window reset.

This differs from free-velocity IPVT/IVPT. All subsequent weight comparisons use a newly matched original parent under this same known-velocity task. Historical sampler numbers are descriptive only, not matched weight controls. Velocity copying is specified behavior, not learned expressive dynamics. No added model parameters or backbone size increase.

Frozen parent cue features are tanh(h_proj(observed state)+instrument1embedding+last observed velocity embedding). A forward hook captures raw readout before tanh; inverse tanh/reconstruction approximations are not used. Original unconditioned features are checked against all original cached rows before adding the cue.66492views comprise55890TRAIN views and10602development views, not66492independent pieces. Training will sample9600views per seed with the unchanged v309draws; it does not consume every cached view.

All66492target/past-velocity labels are independently checked;48distributed feature/future-target-perturbation tests pass (maxfeature error1.878e-6), and48actual native pitch contexts exactly match observed state plus fixed instrument and known velocity.48smoke pairs are discarded, with zero optimizer updates. Old vocal development and whole Rieding remain excluded from training.

The initial v316main attempt aborts during its **parent baseline before any optimizer step**: short2-input11-stream29 predicts a zero-duration NoteOff at its first pair. The raw rejected pair is preserved. No weights from v316exist and no optimizer updates are counted. This is a genuine unsupported timing result, not silently clipped or rerolled. Feature construction remains valid and frozen.

## v317 training and invalid-output reporting

Same cached causal features and intended loss, but the evaluator now records a raw zero-duration rejected pair, stops that trajectory and marks it incomplete. It never changes duration/pitch, adds minimum-duration support or rerolls. All110cases remain in the denominator; incomplete trajectories fail acceptance. Partial trajectories' loop flags are not evidence of improvement. The source-pitch training can still be tested independently, while invalid native generation prevents Studio qualification.

Fresh parent; pitch projection only (reader/embeddings/h_proj/timeheads frozen). Two seeds17/29,200updates each, exact v30924new Torinesi TRAIN +24old vocal TRAIN rows/lengths per batch. Pitch CE129 plus coefficient1 KL to the matched known-NoteOn parent on the four oldTRAIN length1slots. AdamW headLR1e-4, clipping1,4training/1native threads. No v310repeat weighting, v311phase auxiliary, oversampling, corpus expansion or inference correction.400actual new optimizer updates, no reused control-training count. Known-velocity parent baseline has zero training updates.

Fixed final200, no seed/checkpoint selection. Both seeds must preserve parent source1/2/16top1/NLL and long repeat/background cohorts, and not worsen primary80/short30Same8/alternating8; all trajectories must complete validly. Same4 is descriptive. Passing these checks would still not certify human musicality or minimum-Mac latency. Reused development, limited duet/vocal source mix and unknown Lakh pretraining overlap remain limitations; this is personal research, not commercial clearance.

## Verification/backup contract

Save atomic head+optimizer/RNG/next-trace-index snapshots every50steps. Independently replay all400head updates; compare every loss, final parameters and optimizer buffers, recompute source metrics, inspect all accepted native pairs and raw rejected timing, and regenerate four selected native trajectories per parent/candidate (up to288pairs). Source features remain immutable. Final Git archives contain both heads and final optimizer/resume states with hash manifests; original parent and feature caches remain external. This is not a complete workspace backup or an installer.

## v317 fixed-final results: rejected

| Matched known-velocity task model | Vocal correct1 / 2 / 16 (of1240each) | Rieding correct1 / 2 / 16 (of527each) | Primary80 Same4 / Same8 / alternating8 | Short30 Same4 / Same8 / alternating8 |
|---|---|---|---|---|
| Original matched parent | 291 / 269 / 403 | 28 / 70 / 187 | 8 / 3 / 2 | 3 / 0 / 0 |
| Head17 | 278 / 311 / 405 | 34 / 90 / 180 | 12 / 4 / 0 | 3 / 0 / 0 |
| Head29 | 274 / 322 / 395 | 34 / 93 / 172 | 14 / 3 / 1 | 6 / 0 / 0 |

Every model has one incomplete trajectory, short2-input11-stream29, rejected on the first zero-duration pair. Loop flags above remain descriptive across all110cases, including a partial/empty case; zero shortSame8does not establish completion or better music. Each model accepts2616pairs and preserves one rejected raw pair. Across the matched parent and two candidates:7848accepted pairs,3rejected pairs,69planned remaining pairs not attempted after those failures. This is not7920valid generated pairs.

Vocal length16 genuine-repeat correct is parent46/63→43/47; exit correct8/62→6/1, wrong same41/62→40/46. Background349/1115→356/347. Head17 increases primarySame8from3to4; both fail one-note retention and longer-source criteria, and both fail valid-trajectory completion. Neither is installed. These small adaptations do not establish that a different architecture could never work; they show that the tested task cue and400head updates do not meet the goal.

All400head updates independently replay exactly from the original parent, including final optimizer buffers and weight deltas. Parent/candidate source scores independently recompute. All5232accepted candidate pairs are structurally checked;288selected parent/candidate pairs regenerate exactly. The zero-duration case is not repaired or resampled. Two final heads plus optimizer/RNG/resume states are archived with round-trip-verified hashes. Base parent and feature caches remain external.
