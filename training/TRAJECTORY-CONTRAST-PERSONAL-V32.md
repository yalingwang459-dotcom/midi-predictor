# Source trajectory contrast v32

Personal research only, no installer or desktop replacement. No runtime scorer or output rules are added.

## Protocol fixed before training

Unlike v31, do not label a source next note as the expert answer for a different generated prefix. Compare complete24-event trajectories, each scored under its own preceding event history. Source trajectories retain real same-pitch attacks. A source-versus-generated preference is a weak corpus proxy, NOT a human judgment that every generated alternative is bad or every source fragment is musically complete.

Source-only work-round-robin hash selection chooses256TRAIN histories per coarse repertoire (768total), each with>24observed notes. Keep the prefix before its last24notes. The source suffix is positive; the same seed's frozen v30 repaired model generates a raw greedy24-event alternative from the identical prefix. No test prompts, repeat threshold, scale rule or quality filter selects negatives. Freeze these cached alternatives for the experiment; this is not evolving on-policy negative mining. Both paths feed only their own preceding events to their next-event score. Real source suffixes are not labeled onto generated intermediate states.

Use three paired seeds42/43/44, identical v30 warm starts, all302,050parameters trainable. Main batch96 balanced32/style, ordinary pitchCE+.25each remaining event head. Pair batch3 balanced1/style, plus .25positive trajectory imitation(mean pitchCE+.25otherheads over24events) in BOTHarms. Contrast arm additionally uses .2 times `-logsigmoid(.1*((logp_source-logp_generated)-(ref_logp_source-ref_logp_generated)))`. Each logp is the sum of normalized log probabilities of all four predicted event attributes over all24events, under that trajectory's own histories. This is reference-relative sequence preference optimization using corpus-proxy preferences, not a musical-preference guarantee. No gradients through discrete cached events. Frozen reference is the same initial model; trajectory scoring disables dropout but preserves parameter gradients. Both arms score both trajectories and consume identical main dropout and sample streams.

Four epochs104updates=416updates/arm,39,936main rows and1,248pair draws. AdamW1e-4 linearly to2e-5,weight decay.01,clip1. Select lowest original validation macro pitchNLL incl unchanged epoch0. Preserve selected and final weights; inspect source-match and all eight fixed24-note timed raw continuations, including known pop:428. No test-based promotion, no moved-loop or two-note-oscillation pass. Existing POP metric uncertainty and reused holdout limitations remain; no human phrase segmentation is invented.64-event bounded histories, no extra26-quarter cropping, matching prior raw diagnostics. Training compute increases; inference architecture does not change. Mac latency and listening remain unverified.

## Completed results

Each seed cached768source-selected TRAIN pairs, with18,432real source continuation events, including2,576genuine same-pitch steps. None was removed for repetition. All six4-epoch runs completed. No model architecture or inference policy changed.

| Arm | Selected epochs42/43/44 | Selected macro test pitch match | Final checkpoint mean | Known pop:428 selected touching same-pitch runs |
|---|---|---:|---:|---|
| Positive imitation control |4/4/4|29.969%|29.969%|2/14/8|
| Trajectory contrast |4/0/0|29.915%|29.906%|2/5/3|

Contrast is0.053percentage points below the matched control, not an exact-match improvement. Seeds43/44 select unchanged v30 checkpoints, so their selected outputs are not newly learned behavior. Both selected and final checkpoints are independently retained and audited. No checkpoint, seed or objective is chosen post-test for deployment.

The contrast objective was learned on its fixed training pairs: final epoch mean reference-relative log-score margins10.706/10.524/11.506 versus control0.681/1.132/1.063. This is a sequence probability-ratio change, not a musical quality rating.

Raw free prediction remains unacceptable. Contrast seed42's selected/final weights still produce23touching identical notes on pop:256. Final seed43 produces20on quartet:8437280 and16on pop:428; final seed44 produces17on pop:256. Other cases improve (e.g. final seed43 folk:47 becomes1instead of14in the warm start), but moved loops and repeated interval patterns remain. This is not rejected solely on source-match metrics: long-loop failures also persist in the unselected trained weights.

## Fixed-versus-fresh alternative diagnostic

A separate diagnostic uses the first32source-selected TRAIN pairs per repertoire (96total), no test prompts, and final contrast weights. It generates new greedy alternatives from those same source prefixes, without training on them.86/86/89of96trajectories differ from the cached alternatives. Mean reference-relative margin falls from10.275/10.534/11.132(old) to6.415/7.135/6.119(fresh). Proxy-win fractions fall from100%to95.83%/98.96%/95.83%.

This shows reduced separation for refreshed alternatives, but most refreshed alternatives still satisfy the training proxy. It does not establish that stale negatives alone caused free-running loops, or that refreshing them would solve music quality. Training-pair ranking is not a heldout human preference evaluation. The source-versus-generated preference proxy itself remains unvalidated as a musicality target.

## Decision and verification

No promotion, desktop weight replacement, output penalty, sampling/cap rule, daily scheduler or installer. Preserve reproducible code/cache fingerprints and both checkpoint types. Scores are only computed during research training/audit; the desktop predictor gains no runtime scorer. No inference latency improvement or regression has been measured on a Mac.

248Python tests passed. Five new tests verify absence of future suffix leakage into generated contexts; preservation of genuine source repetitions and source tensors/model mode; exact normalized event log-probability summation; reference-relative objective value/gradient direction; invalid input rejection. Training ran with actual attention-model gradients and finite objectives. Scripts compile successfully. Model/cache files remain ignored under `training/runs/trajectory-contrast-personal-v32`.

Reports: `training/reports/trajectory-contrast-personal-v32-evaluation.json` and `training/reports/trajectory-refresh-audit-v32.json`. The latter is a TRAIN-only diagnostic, not an independent generalization benchmark. Existing source rights and metric-annotation limitations remain. No listening or musical-quality certification is claimed.
