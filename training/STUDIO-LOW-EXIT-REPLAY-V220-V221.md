# Lower-dose source-exit replay and matched transfer check

2026-11-20. Research only.1024actual new optimizer updates;360additional read-only continuation probes. Failed acceptance; no Studio update.

## Fixed design

v218replaces up to3positions per12query work cohort with real source pattern-exit positions. v220reduces this to ONLY slot0when its requested history>=4. Consume all three original replay draws from the same218000+seed RNG, so intervention draws nest within v218; original201000+seed source/length RNG is unchanged. Same v203relative parents, shared TRAIN timing vocabulary, loss, AdamW0.001, clipping1,60queries,512updates eachseed17/29. Fixed final checkpoints and unchanged gates versus v206controls and initial parents. No tuning to a best checkpoint or seed.

Source future is used to select a supervised example and its real label; it never enters observed model input. No generated-history relabeling, runtime note repair, new output rule or extra model capacity. Both studies optimize old6049positions only. Sitt remains transfer-only (previously scored, vocabulary exposed), Arban reserved with zero model queries. No blind/cross-style or hardware latency claim.

## v220 training result

|Seed|TRAIN next-pitch accuracy|Dev length4 pitch accuracy|Dev length4 pitch CE|Frozen direction12 cases /12|
|---|---:|---:|---:|---:|
|17|33.92%|11.76%|3.09011|1|
|29|33.61%|16.81%|2.99308|0|

Both candidates pass the unchanged aggregate short-context pitch and duration accuracy retention gates versus controls, but fail onset accuracy retention and strict pitch CE retention. Seed29also fails legitimate-repeat source accuracy retention. Seed17retains a directional failure. Lower-dose replay avoids some of v218's losses but does not pass overall. The gate aggregates histories3/4; at length4alone seed17is11.76%in both ordinary and low-replay models. Earlier prose incorrectly compared an aggregate value to this individual length; corrected against the saved reports. Source-fit and zero-loop proxies are not musical quality.

## v221 transfer result

Reapply the same ten Sitt lines, source-order quartile positions and4/16/all histories from v219to the fixed low-dose checkpoints and controls.90cases/model,360total, each24raw accepts within native64bar meter-specific bounds. This is one reused exercise collection, not90independent works or new blind data.

Full-history30cases/model:

|Seed/model|Direction12 cases|Overlap cases|One duration class|One onset class|
|---|---:|---:|---:|---:|
|17control|16|12|24|21|
|17low replay|5|12|26|22|
|29control|3|11|23|24|
|29low replay|1|14|22|22|

Directional flags reduce19/60to6/60but remain; overlap cases rise23/60to26/60. Same4/same8/AB8/equal-interval8remain zero in BOTH arms of this subset. Rhythm class counts are descriptive, not an aesthetic verdict. v218high-dose directional0/60came with greater fidelity losses. These observations document the tradeoff; they do not override failed v220retention or imply a favorable musicality judgment.

## Recovery and verification

v220recovery archive includes both full final model/optimizer/RNG states, parents and preregistered protocol. Verification restores archive hashes,512step counters, same initial raw behavior, old/new source scores, every development head/length and all24frozen rollouts. It independently replays source sampling and confirms replay RNG equality to v218despite fewer replacements.

v221saves all360compressed traces. Verification checks hashes/flags, zero cached/full-rebuild argmax mismatches and full independent every-step history rebuilds for12fixed trajectories, matching all output events. No model promotion, installation or listening-quality approval.

Next implication: do not keep searching replay strength on the same development material and call it generalization. Both strengths expose a timing/fidelity tradeoff. A different training objective needs its own causal justification and matched control; future blind melodic evaluation requires additional work-separated examples, not repeatedly reusing Sitt or Grieg.
