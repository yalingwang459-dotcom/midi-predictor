# v145: read-only onset and pause-cue diagnosis

Completed2026-11-12. Zero optimizer updates. Installed Studio unchanged. This extends historical v114source/self observation to all fixed v140/v144finals and actual one-note starts, rather than claiming source/self comparison is novel.

Four fixed models, both seeds17/29;30real prefixes and15synthetic one-note starts each. All180native96trajectories exactly match archived events/stops. Forward hooks record actual causal9column inputs, physically masked pitch probabilities, duration/wait modes, last8pitches, known clock and TRAINanchor support; hooks never replace output. Actual source32chains from the same real initial position are observed separately;120initial conditionals match exactly. After divergence, ordinal source/self positions are not matched musical time, and source futures are never assigned as targets to generated contexts. Synthetic starts have no unique artistic gold answer.

## Register drift

v144seed17cold has11long stepwise directional windows. Eight start at zero-based generated index4and3at12; all start before64event context fills, and all begin with a current anchor already in TRAIN. Ten cold trajectories later hit MIDI0/127. This refutes context truncation being necessary for these onsets; it does not prove truncation never contributes elsewhere. Source range36..91is measured from current anchors of actual TRAINpositions, not a desired inference range or newly imposed mask.

Fourteen seed17cold trajectories eventually visit anchors absent from TRAIN. Seven seed29cold trajectories also do so without any physical-bound failures. Therefore unseen absolute pitch alone is insufficient to explain boundary collapse. No hard pitch/range/turn rule follows. Physical MIDI masking remains unchanged; logits/probabilities here are descriptive, not calibrated music scores.

## Pause cues and sampling priors

Every old validation position is rescored in original128row batch dimensions and decisions match cached v143/v144source records exactly. Keep all47actual pauses and every predicted pause, without choosing favorable cases. v144seeds17/29have4/3true-positive pause categories and10/9false positives. All7TPacross the two models follow duration1quarter;16of19FPdo too. All41half-quarter source-pause positions are missed by both models. Mean total pause-class mass is approximately.81/.84forTPand.82/.82forFP; a concentrated prediction is not proof of reliable placement. These source annotations provide one written continuation, not universal musical correctness.

A supplementary **posthoc** TRAINsource/exposure contingency audit (`pause-duration-exposure-v145.json`) reconstructs actual v140andv144source schedules and verifies every hash. Original sampling has positive waits after1quarter in468/3084and453/3064exposures(about15%). Replay has4368/7213and4328/7179(about60%). After1/2quarter, rates shift2.27/2.25%→20.88/20.84%. These are experimental sampling priors, not natural-music frequencies. Unique TRAINhalf-quarter pauses exist in244positions/24works; they are not entirely absent. Old validation has41half-quarter pauses from one CPEBachwork, so cross-work/domain and cue-prior explanations remain confounded. The association motivates a controlled training test; it does not establish an exclusive causal shortcut.

## Verification and next gate

Independent verifier rebuilds native feature ordering/adjacent resets and causal clock from original source or archived generated events, checks every one of17280selfanchor/clock/length states, independently detects onset indices, checks actual source-chain work+line and consecutive attack adjacency, and replays selected fixed/onset queries plus source queries exactly. Generated histories are used solely to reconstruct their own past. Actual verification counts/hashes are in `failure-onsets-v145-verification.json`. Summaries include all models; full64context starting at step0is handled as0, not as an absent value.

Next controlled experiment is TRAIN-only per-source p0/qimportance weighting on the identical v144replay schedule, targeting the original v140experimental risk in expectation. This does not mean original risk is an adequate musicality objective; it tests whether altered priors explain some regressions. No runtime output weighting, forced pause, source retrieval, arbitrary target, new source or installer. v118small source transposition already failed to establish improvement and is not proposed as an untested obvious fix.

Completed verification counts:17280causal selfanchor/clock/length states,827independently reconstructed fixed/onset self queries and360actual-source queries. All180native96outputs match;120initial real source/self conditionals match. The supplemental exposure audit reproduces exactly in a second process with all source-schedule hashes checked. Summaries reproduce byte-for-byte. No optimization or new source in v145.
