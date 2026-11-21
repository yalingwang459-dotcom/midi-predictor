# Fixed model probability-selection audit

2026-11-21. Zero optimizer updates, no model or Studio change. This is a decoder experiment, NOTa reclassification of failed training pilots.

## Frozen comparison

Four fixed v240final research models (old-only/solo-expanded, seeds17/29), all12reused synthetic4/4prefixes,24raw accepts each. Freeze model hashes, cases and stochastic seeds11/23/37/41/53/67/79/97before inference. Three arms:

- greedy: existing five-head raw argmax;
- pitch_sample: full untruncated temperature1pitch softmax categorical, other heads greedy;
- all_sample: independent full temperature1categorical selection from allfiveheads.

No top-k/top-p, temperature search, pitch/repeat/range mask, hard turn, retries, rejection resampling, output correction, source futures or best-seed selection. Existing physical/project/unsupported-event decoder stops preserved and would be counted. No invalid stops happened in this finite run. Consume five fixed uniforms perstep in BOTHsampledarms, even unused timing draws; same uniforms across models/modes couple trials as common random numbers, not independent experiments.

Use inverse CDFof double-precision softmax. Set finalCDFentry to1solely for floating sum roundoff, not a musical constraint. Record all classes, uniforms, head entropy/probabilities, events and stops. Greedy baselines reproduce all48previous source-independent raw event trajectories. Total816trajectories:48greedy+384pitch-sample+384all-sample.

## Results, denominators explicit

Expanded-model subset (two model seeds combined):

|Selection|Trajectories|Direction12 cases|Same8 /AB8|Overlap cases|>octave leap cases*|
|---|---:|---:|---:|---:|---:|
|greedy|24|11 (45.8%)|0 /0|3 (12.5%)|0|
|pitch sample|192|0 observed|0 /0|53 (27.6%)|40 (20.8%)|
|all sample|192|0 observed|0 /0|188 (97.9%)|49 (25.5%)|

*Any accepted interval>12semitones, INCLUDINGobserved-prefix→first-suggestion boundary. Initial derived tally omitted this boundary; corrected before verification without changing generated traces. Large leaps/overlaps can be legitimate music in context, so these counts are descriptive, not universal aesthetic failure rules.

Old-only models also have0observed sampled direction12cases (greedy2/24), and increased overlap34/192pitch-sampled and185/192all-sampled. All816trajectories complete24accepted events. Source-independent randomness breaks persistent greedy directions in these fixed examples, but can create less coordinated timing and larger motion. Pitch-only sampling still changes subsequent model states and timing argmaxes; its rhythm is not invariant along the new path.

This does NOTdemonstrate improved learned musicality, a solution to every same-note complaint, reliable stylistic/phrase structure, or a safe new Studio default. Short repeats can occur outside selected proxies. Sampling can look nonrepetitive while remaining musically incoherent. Timing overlap frequency does not itself prove every event is bad music. Need human phrase-level listening and appropriate source/role evaluation. Historical raw-greedy training gates remain failed and unchanged; no new threshold/seed is selected to rescue them.

## Verification

Replay all92160precommitted sampled uniform numbers and all19584attempts, with no rerolls. Verify trace/model/protocol hashes, each generated event's actual interval/duration/onset/overlap identity and all pattern flags. Independently rebuild full observed history at EVERYstep for36fixed trajectories and use a separate Pythonmath.exp/cumulative-probability implementation instead of Torchsearchsorted; chosen classes and complete event sequences reproduce. Cached/full-rebuild sampled and greedy choices have0mismatches in recorded checks. Unit tests verify inverse-CDFmass on a uniform grid, zero-probability categories and pitch-only head isolation.

Compressed traces retain all random seeds/outcomes, not only favorable samples. No reserved-work model queries, source data additions, vocabulary fitting, new checkpoints or installer. This is a reused-prefix finite decoder diagnosis, not blind/source-independent population evidence or low-end Mac end-to-end latency certification.

Useful implication: maximum-probability feedback is an observable contributor to persistent direction under these models, while uncoordinated probability draws are not sufficient evidence of music quality. Any future change needs its own frozen protocol and evaluation of timing/conditional coherence; do not silently add repeat suppression or call sampling a successfully trained model.
