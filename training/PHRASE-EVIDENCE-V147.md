# v147: actual corpus and current supervision evidence

Completed2026-11-12, source/data review only. No optimizer update, neural candidate query or Studio change. This follows the failed source-risk weighting trial rather than another quota/loss sweep.

## Executed corpus, not row count as repertoire

Current TRAINmembership has22101source positions,46canonical work IDs and11split groups.34of those work IDs are accepted studies from one KoppraschOp6collection,11416positions(51.7%of unique source positions). This is one collection, not34independent composers/styles. Work/line/metadata counts are in `reports/phrase-evidence-v147.json`.

Actual exposures differ from raw source proportions: v140original sampling uses16384horn rows of65536slots per seed(25%); v144replay andv146weighted replay both show22090/22108actual horn appearances(about33.7%). v146loss weights alter target risk, so appearance counts must not be described as its effective weighted risk. Many repeated windows are not new compositions or new music quality evidence. Legacy parser `training_admitted`flags are retained immutable metadata; this audit measures actual executed membership/schedules, not those historical flags.

The four source cohorts are5984older selected lines,11416horn studies,4533complete-line expansion positions and168complete Purcell voice positions. BWV1013contributes3782positions/four movements but remains ONEalready-trained work. Other expansion lines include an accompanied flute line and vocal lines. Source-preserved monophony and named-voice identity do not prove every isolated line works as an independent solo melody. Missing old `domain`metadata is explicitly UNSPECIFIED, not invented genre evidence.

## What the current objective actually supervises

All22101current TRAINtargets contain only role/pitch/written_duration fields. Native batch tensors provide four labels: relative next pitch, note/grace role, written duration and intervening wait. Inputs are9causal feature columns plus learned observed-pitch encoding; source IDs and genuine future attributes are not inference inputs. Current explicit phrase/cadence target positions:0. A64event window is not a phrase annotation.

This does NOTprove implicit phrase learning is impossible or that adding phrase labels automatically solves the problem. Old experiments already test relevant ideas:

- v8human cadence/phrase-marker auxiliaries: marked-position class matching improves, but free continuations still cycle or run chromatically. Selected piano voice was not independently verified as a solo melody.
- v9phrase-distance auxiliary: no material next-note gain; ending recall0in all seeds.
- v10balanced distance auxiliary: ending recall68.5–73.2%but precision4.38–4.92%; loops remain. Score-threshold gates found no usable calls, not100%precision.
- v32/v33/v35whole-trajectory corpus-proxy preference/refresh/margin trials: failed as loop fixes; source-preferred proxies were not human quality labels.
- v60future8events andv113future2/4/8pitch auxiliary: failed to establish stable phrase development. An auxiliary future head is not a persistent learned phrase plan.
- v79Quantztheme/variation candidate: verified formal relation but no justified exact phrase/note correspondence or broad work coverage. Do not present the same proposal as new.

The Mozart annotation work was isolated personal NC-SA research and was not mixed into the current source corpus in this step. Its rights/voice/coverage limits and all earlier negative reports remain intact. Source evidence file hashes are recorded.

## Verification and next gate

A second process exactly reconstructs source membership/work/group/exposure accounting and checks every current TRAINnative label vector independently against raw source fields(22101). Four-head shape and9column input checks pass. Source schedules match archived model reports. No new source is admitted or queried by a predictor.

Next work needs source-supported structure and faithful data representation, with an explicit definition of the one-note target and whole-work grouping. New raw score count alone is not evidence of a better model. v148is a concrete intact-source form/representation candidate, not another claim of completed phrase training.
