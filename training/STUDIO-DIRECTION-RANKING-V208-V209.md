# v208 direction audit and v209 ranking-loss trial, 2026-11-20

The training intervention fails acceptance for both seeds. Better source-direction recognition does not establish better free continuation. No installer, Studio pin, runtime decoder or accompaniment model is changed.

## Prior-art review and read-only v208 audit

v123already documented source-context turn errors and the distinction between summed direction probability and the mode of individual pitches. v18tried source-repeat-exit unlikelihood; v35tried trajectory margins; v113/v192tried genuine future-attack auxiliary supervision; v107and v204tried history/contour information. This stage is a current-MIDI-representation replication/extension, not a newly discovered generic cure or a repackaging of future-head supervision.

The audit retains all eight fixed v206/v207models (both seeds,0/10/25/50%source mixtures), uses genuine4/8note runtime histories for all old6,049positions, Sitt3,998positions and historically reused Grieg119positions. It records source/mode direction counts, summed negative/zero/positive pitch probability, direction NLL and group-mode versus individual-pitch-mode disagreement. Counts are position-weighted, not the work-weighted v207sampler. Nested contexts/history lengths are correlated, not independent compositions. Arban is excluded from model queries.

For old TRAIN with8note histories ending in at least6same-direction observed intervals, there are142positions;59/142actual successors continue in that direction. The0%controls choose continued direction90/142times in both seeds. The50%mixture models choose121/142and130/142. Direction-probability mass and the highest individual pitch can disagree; those group decisions are diagnostics only. They neither prove calibration nor justify a group-first decoder. Source references are observed composition answers, not the only musically acceptable successors or aesthetic annotations.

## Frozen v209 training intervention

Reuse fixed v206old-only controls with zero new control updates. Both candidate seeds17/29start from the same v203relative parents, same shared19/15/24timing vocabulary, source IDs, history lengths, fresh AdamW0.001,clip1,512updates and60old-source queries per update. Only the old6,049position pool is optimized. Sittis scored for transfer, not optimized in this pair; it has been historically queried and is not blind. Its previously designated TRAINtiming vocabulary is shared with the controls, so interface/capacity are matched. Arban remains excluded.

Add0.2times the mean hinge `max(0,0.5+largest wrong-direction logit−true successor logit)` to the unchanged five-head source CE loss. Groups partition signed next intervals into negative, repeated and positive; they do not impose a diatonic key or use a run-length threshold. The objective is symmetric across all three true target groups, including genuine repeats and continued motion. Incorrect alternatives are defined relative to the particular recorded source target, not declared universally bad music. All labels come from genuine adjacent source notes. No labels are attached to divergent generated contexts, and no source examples are oversampled or relabelled.

This is related in spirit to earlier source-ranked objectives, but differs from trajectory/source-preference margins and repeat-only exit penalties: it is a single-observed-target pitch-logit ranking term across direction groups, applied to every valid TRAINquery, with no added heads. It is an exploratory loss change, not an established solution. At inference the exact existing255class pitch argmax and timing decoder remain unchanged; there is no group-first choice, correction, cap, forced turn or runtime calibration.

Coefficient0.2,margin0.5and final512were fixed before training. Both seeds must pass generic failure/retention/minimum-benefit gates against matched controls AND the shared-vocabulary initial parent, plus zero direction12/constant-interval8cases on the frozen12sketches. The v206new-source-fit-gain criterion is specific to source expansion and does not apply to this old-only objective trial; Sittfit remains diagnostic. Generic gates are unchanged, and no threshold/seed/checkpoint is selected after outcomes. Historically reused development and sketches are not blind or listening acceptance.

## Results

| Measurement | Control17 | Ranked17 | Control29 | Ranked29 |
| --- | ---: | ---: | ---: | ---: |
| Old full-source pitch accuracy |34.30%|34.95%|34.62%|34.70%|
| Old genuine-repeat accuracy |7.25%|6.52%|23.91%|21.74%|
| Development3/4-note pitch accuracy |15.97%|15.97%|17.65%|16.81%|
| Development pitch CE |3.0655|3.0048|2.9686|2.9074|
| Frozen direction12sketch cases |1|2|0|0|

All12sketches complete24acceptances per new model; no same4,same8or alternating8flags occur on this reused roster. Seed17introduces directional degeneration; seed29fails genuine-repeat retention against its control. Both worsen development pitch CE relative to their own initial parent and lose additional parent capabilities. Both fail acceptance despite improved development CE versus the worsening matched continuations.

Post-training source calibration shows some local improvement: on old8note/run3–5contexts, mode-direction accuracy improves from53.69%to56.10%for seed17and56.79%to58.08%for seed29. On run6+contexts the continued-direction mode rates remain59.86%and61.27%, against41.55%actual source continuation. These diagnostics do not establish generalization, adequate calibration or musicality, and do not override free-generation/retention failures. The result rejects this fixed objective as a remedy, not every possible ranking method.

## Verification and preservation

Fourteen relevant loss, class-expansion, batching and gate tests pass. Gradient tests establish symmetric treatment of true negative/repeat/positive targets, no logit mutation, zero loss at the required margin and exclusion of masked labels. Independent archive restoration reproduces every frozen sketch and full old/new-source score, verifies protocol/audit/data/parent/checkpoint/control hashes, every optimizer counter at512, positive logged gradients, initial parent behavior and identical old/new-generator states with the unused-new-data control. Gates and the aggregate decision are independently recomputed. There are1,024actual new optimizer updates across two runs; control updates are zero, and Arban model queries are zero. Activity and local source fit are not effectiveness.

`research-archives/studio-ranking-v209/recoverable-v209.tar.gz` preserves both complete final model/optimizer/generator states, both parents and the exact protocol. Baseline/current-direction audits, per-run/combined/verification reports, loss/tests and reproducible training/audit/verification code are retained. The archive contains no corpus or user music. The completed-run guard reports zero new updates rather than silently repeating the experiment. The separate multitrack accompaniment model is neither trained nor validated here.
