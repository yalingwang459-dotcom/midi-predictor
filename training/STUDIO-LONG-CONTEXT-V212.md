# v212 source-frozen native short/long context evaluation, 2026-11-20

This stage performs **zero optimizer updates**. It expands evaluation rather than producing new weights or a musicality cure. All previously rejected models remain rejected; no Studio model, installer, runtime decoder or accompaniment model changes.

## Source-first matrix and native contract

Freeze the roster and all six checkpoint hashes before new inference: v203relative parents, v206old-only sparse controls and v211dense candidates, seeds17and29for each. Use the existing nine MIDI lines from six canonical works (five TRAINworks and historically reused Griegdevelopment). These are not new/untrained/blind test works or standalone-aesthetic certification; accompanied vocal/violin-line roles retain their source limitations. Arban remains excluded.

For each line, retain source positions with at least four observed attacks and24actual future attacks inside the native64bar project. Choose source-order25/50/75%indices of that eligible list, without model-output selection. Each of27source cuts is queried with4,16,64or all observed notes, naturally capped. Preserve original absolute timestamps identically across paired windows, so changing context length does not change current clock or remaining project time. Every initial payload passes the shared runtime history preparation. There are108case windows per model,648case-model probes total. Of these,300have more than32observed notes, representing47distinct long input windows; capped duplicates and model/window comparisons are correlated.

The project validator permits inputs up to4096beats, while the research engine/frontend's output/project bound is64bars, namely `64*numerator*4/denominator`. A universal256beat limit is correct only in4/4. This audit uses the actual meter-specific limit and records the tiny backend/frontend boundary-tolerance distinction without clipping notes. Eight case windows begin after256beats and are valid under their actual meter. Earlier4/4cold benchmarks remain valid under256; older real-prefix256checks are not a universal native-bound test. Whole source works and historical reports are preserved, not silently truncated or retroactively reclassified.

Generation receives only the selected observed notes and meter, never source future events or targets. It uses the unchanged raw five-head argmax and native cache-advance semantics for24successive acceptances. No repeated-note cap, forced turn, source retrieval, alternate decoder or output correction is added. Full-history logits are crosschecked at steps0/7/15/23. Overlap, timing-head disagreement and class diversity are diagnostics, not universal aesthetic prohibitions. This is an API-shaped candidate-engine test, not installed-GUI or Mac latency certification.

## Results and context ablation

All648probes complete24notes, but completion alone is not musicality. Across2,592cache checkpoints there are zero argmax mismatches; the maximum cached/full logit difference is about5.49e-6.

With actual inputs differing,16notes versus all prior notes yields identical24note pitch sequences in161/162paired case-model comparisons and identical full MIDI events in159/162.64notes versus all yields identical pitches and events in132/132comparisons. These comparisons retain every model and source cut; they are not162independent works. Initial pitch-distribution total variation for16versus all has median0.000169and maximum0.05396;64versus all has median about1.73e-10and maximum6.50e-7. Thus mode choices mostly remain unchanged, not every probability or earlier-context contribution. This does not prove that the model literally reads only16notes, that earlier information is wholly absent, or that memory is the sole failure cause.

The full-prefix subsets, both seeds combined, each contain54case-model probes:

| Model stage | Alternating8cases | Direction12cases | Cases with overlap | One duration class /24outputs | One onset-delta class /24outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| v203parent |3|27|21|35|36|
| v206sparse control |0|15|13|44|43|
| v211dense candidate |0|15|13|44|43|

Ordinary continuation reduces some parent pitch flags while rhythm class diversity often falls; dense-history training gives no additional full-prefix advantage over its matched sparse control in these summary measures. Full per-seed/per-window results are retained. Many authored scales/repetitions and uniform rhythms can be valid, so flags are not composition laws. Original-source-next agreement or lack of flags is not a substitute for musical listening.

For42/54full-prefix probes per stage the recorded next24source notes contain multiple duration values. Nevertheless generated duration classes are constant in29such parent probes and35such sparse/dense probes. This reference is one authored continuation, not the only valid alternative and not necessarily time-aligned after free branching. Overlapping notes are recorded without declaring every overlap wrong or repairing it. These signals, together with existing rejection gates, prevent claiming that more visible history or successful serialization solves the user's problem.

## Independent checks and preservation

Ten relevant native-bound/cache/model tests pass. They cover meter-specific rejection without clipping, valid9/4events beyond256beats, preservation of raw repeated pitches, immutable input prefixes, and cache/full rebuilding on real70note histories.

The verifier reconstructs the entire source-eligible quartile roster independently, checks protocol/source/helper/checkpoint/trace hashes, recomputes pitch/run flags from events with a separate group-based implementation, reconstructs raw class-to-note pitch/time/duration/velocity, validates native bounds and timing diagnostics, and checks all648traces. It selects first/last source case per model/history variant deterministically and replays48trajectories with a full prefix rebuild at EVERYprediction, independent of the cached runner: zero class mismatches. Post-evaluation older-context probability-influence and source-rhythm diagnostics do not alter acceptance or select checkpoints.

`research-archives/studio-long-context-v212/*.json.gz` retains all six complete trace sets, hash-pinned in the compact report. Frozen protocol, summary, independent verification/influence/rhythm records, reusable probe/tests and evaluation/verification scripts are preserved. Existing checkpoint archives remain unchanged; no new model weights are claimed. The completed-run guard avoids silently rerunning the matrix. There is no promotion, heldout Arban consumption, Mac timing certificate or separate accompaniment-model improvement.
