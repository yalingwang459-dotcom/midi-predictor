# Source turn learning and balanced transition pilot, 2026-11-24

Research only. No Studio or installer update; no model promoted. Same-note and musicality requirements remain unresolved.

## v247: frozen diagnosis before new training

Four frozen v240/v245 models were queried on all6962 admitted TRAIN positions, using up to16 actually observed MIDI notes. True next source pitches are evaluation labels only. Source spans remain separate. The four models'12saved greedy gap-clock trajectories were also rebuilt, with causal suffix1/4/16 ablations. No altered output, new teacher labels, heldout queries or parameter updates.

There are189 source positions with at least6strict same-sign intervals in the visible history. At108 of these positions the actual next source pitch exits the direction (including a repeated note). The v240 expanded controls still choose continued motion on85/108(seed17) and67/108(seed29). The v245 gap-only models do so on75/108 and79/108. This is a source-fidelity deficit, not merely an artifact of generated histories; the actual score's next note is not the only aesthetically valid answer.

The model's most likely individual interval can differ from its largest aggregate negative/zero/positive probability mass. This is logged, not used to replace decoding with a forced direction. On generated histories, the full-prefix pitch mode matches a four-note suffix on245/288 and278/288 queries in the v240 controls (236/288 and278/288 for gap-only). This is finite behavioral sensitivity, not proof the model ignores all older context or a cause of musical failure. Source versus generated contexts have different distributions.

All27848 source labels and visible-tail counts independently verified;204 source queries reproduced with full-history inference and independent Python probability calculation; all1152 generated histories and their3456suffix queries reproduced. No development/reserved model calls.

## v248: matched additional-budget training

Both seeds start at their same v240 expanded final weights. Each has a fresh uniform control and a balanced candidate,256updates perrun, batch60, AdamW0.001, clip1:1024 total new optimizer updates. Both arms retain identical source mix, base work/span/position/context draws, original five-head loss, architecture and raw delta decoder. This deliberately returns to the original decoder; the failed gap contract is not silently deployed.

For one third of base sample slots, the candidate attempts source replay rotating four source-defined strata: three same-direction intervals followed by exit or continuation, and four same notes followed by exit or continuation. Only contexts of at least4notes are eligible; no source span is stitched, no generated history gets an invented source label, no pitch is edited. Empty pools or shorter contexts keep the original sample. Future notes affect source sample selection and target only, never the observed input. Separate constant replay RNG preserves common base streams. This revisits the replay family with both sides of transitions and current solo mix, unlike v218/v220 exit-only replay; it is not an entirely new family of methods.

Important coverage limitation: the admitted source pools contain no four-identical-note exits OR continuations. Old TRAIN has726direction exits/580continuations, solo TRAIN83/131. Consequently, the run performs **zero repetition-stratum replay**. Legitimate repeat labels remain in ordinary source samples; this is not targeted same-note recovery training. This lack of support should have been highlighted before allocating the pilot budget. No synthetic targets were fabricated to fill it. Future repeat-learning claims require explicit nonempty-pool preflight and source counts.

Actual candidate replacement counts: seed17 has744direction exits and734continuations; seed29 has711exits and685continuations. Of5120candidate slots perrun, respectively3642 and3724 retain originals because the requested stratum is absent or the visible context is too short. The unchanged10240slots retain base sampling.

| Raw greedy cases,12perseed | Uniform17 | Balanced17 | Uniform29 | Balanced29 |
|---|---:|---:|---:|---:|
| Complete24 |12|12|12|12|
| Same8 |0|0|0|0|
| AB8 |1|0|1|3|
| Direction12 |2|3|0|0|
| Old source pitch accuracy |37.68%|37.64%|35.64%|34.98%|
| Solo source pitch accuracy |40.74%|40.74%|42.94%|41.73%|

Both candidates fail unchanged training gates. Seed17 resolves one AB case but creates a directional case and worsens development CE; seed29 creates more AB cases. Both also fail comparison with their starting parent. Finite zero same8 observations do not establish the user's repeat issue is solved. More identical updates are not justified by these results. No production quality or listening approval is claimed.

The v248 verifier independently reconstructs source pools, every supervised sample draw, context eligibility, empty-pool fallback and generator state, verifies final optimizer counts and recoverable parent/checkpoint hashes, and reproduces source/development scores and all48 raw sketches. Final model/optimizer/RNG states and both parents are in recoverable-v248.tar.gz. Original historical timing-transition replay module/tests remain unchanged; this experiment uses a separate source_pattern_transitions module.

## Next research boundary

Do not repeat timing cleanup, exit-only oversampling or random sampling as a claimed musical cure. First improve source coverage audit for short repeated-note contexts, genuine continuation/exit support and independently phrased solo material; keep canonical-work splits and source-license provenance. Any new architecture/context objective needs a fixed matched control and review of prior attention/phrase trials (v101,v131,v139,v192,v204) before spending another run. This report schedules no background training and does not promise automatic future results.
