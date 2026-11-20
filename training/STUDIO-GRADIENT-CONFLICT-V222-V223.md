# Current causal MIDI shared-gradient audit and bounded projection trial

2026-11-20. v222zero optimizer updates; v2231024new updates. Failed combined acceptance, no installed changes.

## Diagnostic

v222uses16fixed work-balanced TRAIN batches of60queries per checkpoint, two seeds, parent and ordinary512step states, uniform/low/high-source-exit variants:192gradient observations. All samples are actual source histories with real targets, same original draws per variant. Measure pitch CE versus the remaining exact weighted role/duration/wait/onset loss on shared embedding/recurrent parameters. Exclude output-head parameters. No development, Sitt or Arban model queries.

78/192pairs have negative shared gradient dot products. Mean cosine varies by state/variant (-0.0223to0.1498); therefore conflicts exist locally but are not universal or a proven cause of failed melody. This repeats the historical gradient-conflict question under the current causal MIDI representation and source-replay design, rather than claiming a newly discovered general mechanism. Autograd verifies gradient-sum identity; parameter fingerprints and absent accumulated grads verify no state mutation. Independent arithmetic verifies dot/norm/cosine identities and all summaries.

## Matched optimizer trial

v223uses the identical uniform source queries, source-label five-head loss, v203relative parents, shared timing vocabulary,512update budget per seed, AdamW0.001and clipping1as v206old-only controls. No source-exit replay or new training sources. Original source and history RNGs match controls. Compute shared pitch gradient a and other-task gradient b. If a·b<0, replace the shared summed gradient by:

`a + b - (a·b)/(b·b) b - (a·b)/(a·a) a`

Otherwise retain a+b. Output-head gradients remain the original summed-loss gradients. Apply clipping to all gradients and ordinary AdamW. This is symmetric two-task gradient projection, not inference-time adjustment, repeat limiting, forced turn, target alteration or a new music rule. Tests check aligned/zero/opposed tasks and conflict resolution; no model promotion is implied by local algebra.

The preregistered protocol retains inherited source-exit pool metadata and an oversampling caution from the previous trainer; these are inactive: the v223loop performs no source-position replacement and the dedicated verifier independently replays uniform source sampling. RNG `dense_generator` is retained unused for archive compatibility. No dense-history or exit intervention occurs.

|Seed|Projected updates /512|TRAIN pitch accuracy|Dev length4 pitch accuracy|Dev length4 CE|Frozen direction12 cases /12|
|---|---:|---:|---:|---:|---:|
|17|182|34.20%|11.76%|3.09384|2|
|29|202|34.55%|16.81%|2.97326|0|

Both seeds pass the unchanged aggregate pitch/duration/onset accuracy tolerance gates and source pitch/repeat/change retention versus controls. Seed17fails strict pitch CE retention and increases directional failure cases1→2. Seed29passes structural/retention checks versus its ordinary control but resolves no control same/ABcase; mean short-context pitch CE gain0.00908is below the preregistered0.02minimum-benefit threshold. Neither yields combined efficacy versus the shared initial parent. BOTH-seed fixed-final requirement fails. Do not promote seed29selectively or lower the threshold.

All24candidate sketches complete24notes and have zero same4/same8/AB8/equal-interval8flags, as ordinary controls already did; that is not evidence of solving the user's repetition problem or aesthetic quality. No broader transfer run is warranted to override this failed fixed gate. Existing Grieg/sketches are reused, not blind; no Mac latency certification or novel listening acceptance.

## Recovery and evaluation separation

Recovery archive contains both complete final model/optimizer/RNG states, parents and protocol. Verification restores hashes,512optimizer counters, projection flags, initial behavior, old TRAIN and Sitt transfer scores, all development heads/lengths and24frozen rollouts; independent RNG replay confirms no source-exit replacement. No extra verification optimizer training.

Existing source isolation records were reviewed: old TRAIN remains five works, Sitt transfer is one reused collection with vocabulary exposure, and historical v112sources were previously evaluated against older lineages. None can be relabeled newly blind merely because this model version differs. Arban exercises remain reserved with zero queries, and are not the unaccompanied classical-melody listening standard requested by the user. Additional genuinely unexamined work-separated melodic material is still needed. No new blind corpus is claimed here.

Conclusion: the measured local gradient interference is insufficient grounds to expect improved raw melody from this projection. Keep the failed candidate archived; do not continue tuning replay strengths or projection thresholds on the same reused development works and claim cross-style progress.
