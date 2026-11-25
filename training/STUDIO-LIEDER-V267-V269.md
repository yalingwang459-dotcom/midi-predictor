# v267–v269 — expanded source preparation and rejected matched training

This stage includes real optimization: four fixed runs, two seeds × two source mixtures × 256 updates = 1,024 updates. No output repair, installation or promotion. The trial fails both seeds; musicality remains unverified.

## Frozen source expansion

Pinned CC0-declared OpenScore/Lieder source, same v263 catalogue and conservative composer exclusions. Before reading note content: first 24 candidate composers by a new fixed hash, up to two unseen collection groups each, first score path per group. The actual roster is 37 scores, not 48. Failed selections are retained, never replaced. Fifteen pass the existing strict role/rights/navigation/ordinary-note contract. 2,075 retained notes independently match music21 sounding pitch, local onset and duration. Source bodies are archived and verified against Git blob identities. Accompanied vocal melodies are not instrumental gold; CC0 project declaration is not worldwide clearance of every underlying composition or prior weights.

Raw retained segments provide 30 exits and 37 continuations after four equal pitches, across 2/2, 3/4, 4/4 and 6/8. Training-length >=17 filtering leaves 41 segments, 1,066 targets and **16 exit / 13 continuation contexts**, supported by five/three collection groups respectively. Do not report the larger prefilter counts as training examples. Windows can overlap and are not independent pieces.

v268 verifies 2,214 runtime prefixes and as many future-mutation invariance checks, original bar phase, exact target timing vocabulary masks and source archive re-extraction. All target timing labels are representable. The finite historical comparison checks 105,617 exact 16-note windows from all previously indexed candidate schemas, including ordinary spans from raw events. No exact historical or cross-score pilot window matches. This is not exhaustive canonical alias, arrangement, approximate rhythm or polyphonic duplicate certification; unsupported score content remains excluded. Historical content screening is not a model evaluation or new TRAIN admission of old heldouts.

## Matched trial

Fixed v240 relative GRU48 parents, existing v261 timing vocabulary, unchanged five-head source cross entropy and raw five-head argmax. Legacy pool: old five works, two solo works and one horn collection, 18,266 targets. Group/work-uniform target-uniform sampling, unchanged suffix lengths. Control receives 60 legacy queries; expansion receives the first identical 48 plus 12 new collection-uniform source queries. Both draw all 60 legacy candidates before arm selection; separate RNG for new data. This intervention changes the mixture and reduces legacy exposure 20%; no claim to isolate all distributional mechanisms. Fresh AdamW 0.001, clip 1, fixed 256 updates. No repeat oversampling, new model feature, extra loss, reranking or caps. Reused development score and 12 fixed prefixes are not blind tests. Acceptance fixed before optimization, both seeds and parent/matched retention gates required.

| Seed | New-source pitch accuracy control → expanded | Direction12 cases /12 control → expanded | Same8 cases /12 control → expanded |
|---|---|---|---|
|17|21.67% → 27.95%|6 → 9|0 → 0|
|29|20.83% → 26.74%|9 → 10|0 → 1|

Expanded seed29 `same3` prefix is three F4 (MIDI65), followed by 24 additional F4. All trajectories complete24; failure is not an early stop. Source gain is TRAIN fidelity, not effective musical continuation. Both candidates fail fixed gates despite better development pitch CE. No seed/checkpoint selection or retries for a lucky draw.

A post-trial **source-only 16-note-history diagnostic** queries all 29 four-equal-pitch source contexts at every frozen endpoint (zero updates). On 16 actual exits, wrongly predicting another same pitch changes control→expanded **1→13** for seed17 and **0→14** for seed29. Exact exit pitches remain **1→1** and **2→1**. On 13 legitimate continuations, correctness improves **4→13** and **4→11**. Thus the aggregate source gain hides increased failure to leave repetitions. This finite intervention does not prove a universal cause or that more diverse data cannot help; this small mixture/budget/model recipe did not learn the distinction.

## Recovery and next direction

Recoverable archive includes both actual parent weights, all four final weights, AdamW states, generators and Torch RNG. All optimizer counters verified at 256. Source archive, label/runtime reports, training curves and rejected final diagnostics are preserved. Previous parser boundary tests passed again; no shared model implementation changed.

Do not repeat this identical mixture or raise epochs and call it a solution. The next justified diagnostic is source continuation/exit discrimination under identical repeated suffixes but different earlier context across this broader corpus, including whether longer-range phrasing information or representation distinguishes the real exits. Prior source-pair/count/loss trials remain failed evidence; a new intervention needs a materially different hypothesis and matched verification. No claim that this report itself improves Studio or guarantees the next approach.
