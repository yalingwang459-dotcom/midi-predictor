# v210 coverage audit and v211 controlled dense-history replication, 2026-11-20

Both candidates fail acceptance. Better exposure to intermediate history lengths does not produce stable improvement. No Studio pin, installer, runtime history truncation/decoder, or accompaniment model is changed.

## Audit and prior-art review

The actual Studio backend consumes the selected track's chronological observations without a32note truncation. However, the frozen24output cold-sketch roster starts from3/4notes, so every input in these probes remains within32notes. Their failures cannot be attributed to exceeding the training maximum. This statement does not cover long imported projects or imply that those projects are adequately trained/evaluated.

Replay the complete current v206old-only source/query/length schedule for both seeds17/29and match the saved final sampling generator states. Each has30,720queries; explicitly requested lengths are1,2,3,4,8,16,32. Naturally shorter source prefixes do expose other lengths:480queries(1.5625%)and497queries(1.6178%), so those lengths are rare, not absent. The audit also retains the first diagnostic-flag end and its actual input length in all v206/v207/v209trajectories. A first flag endpoint is not the first aesthetically wrong output or proof of causality.

v140already tested sparse short-context learning and v156tested dense requested lengths under older score/model representations, with negative or mixed outcomes. This trial is a limited conditional replication under the current native-MIDI observation and relative-input GRU, not a new cure or proof that length coverage is the sole problem. Prior results remain unchanged.

## Frozen intervention

Reuse both fixed v206old-only sparse controls with zero new updates. Candidate seeds start from identical v203relative parents, same19/15/24timing vocabulary, source positions and actual successors,60queries/update, fresh AdamW0.001,clip1,512updates, ordinary five-head CE, and unchanged raw argmax decoder. There is no direction-ranking loss, new training music, augmentation, invented generated-history target or output repair. Sittis evaluated for transfer only and is historically reused. Arban remains excluded from all model queries.

Preserve every original1/2/3/4request and every odd slot in each12query work cohort. In even slots originally requesting8/16/32, draw a replacement uniformly from the25intermediate lengths5..31excluding8and16. Original sparse draws are still consumed; a separate saved generator controls dense requests, leaving all source IDs/labels unchanged. The first visible incoming interval is recomputed through the shared runtime window builder. All originally effective1–4note inputs remain identical, including source-capped short prefixes, so the requested one-note interaction is not traded away.

Protocol and support are fixed before optimization. Both seeds at final512must pass unchanged generic failure/retention/minimum-benefit gates against matched sparse controls AND the shared-vocabulary initial parent, plus zero direction12/constant-interval8sketch cases. No checkpoint/seed choice or post-result threshold relaxation is made. Historical Grieg119positions and12sketches are reused technical probes, not blind or cross-style/listening acceptance. The v206new-source-fit criterion does not apply because no Sittpositions are optimized.

## Actual exposure and outcomes

| Measurement | Sparse17 | Dense17 | Sparse29 | Dense29 |
| --- | ---: | ---: | ---: | ---: |
| Effective intermediate-length queries |480|6,620|497|6,714|
| Effective intermediate exposure |1.56%|21.55%|1.62%|21.86%|
| Old full-source pitch accuracy |34.30%|34.25%|34.62%|34.49%|
| Old genuine-repeat accuracy |7.25%|7.25%|23.91%|23.91%|
| Development3/4-note pitch accuracy |15.97%|15.13%|17.65%|17.65%|
| Development pitch CE |3.0655|3.0632|2.9686|2.9670|
| Direction12sketch cases |1|2|0|0|

Seed17changes6,470requested lengths and6,233actual inputs; seed29changes6,551requests and6,306actual inputs. Both retain all originally short contexts. All12sketches complete24acceptances per model, with no same4,same8or alternating8flags on this roster. Dense17introduces directional degeneration. Dense29passes matched structural/retention checks but has no qualifying benefit: pitch CE gains are only0.00229and0.00167versus sparse controls, below the predeclared0.02minimum, and no failed same/alternating cases are resolved. Both also lose parent development capabilities. The greater exposure is real, but it is not effective musical training or a cure for the user's original failure.

## Verification and preservation

Fifteen relevant coverage, batching, relative-model and gate tests pass. They check preservation of short requests/capped inputs, allowed changes, full requested support and deterministic draws. Independent verification restores both archived model/optimizer states, reproduces every frozen sketch and old/new-source score, checks hashes and every optimizer counter at512, confirms positive logged gradients, identical initial parent behavior and source/new-data generator states against the controls. A separate schedule implementation reconstructs every sparse/dense request, actual capped length, changed-request/input count, dense generator state and the original v210coverage histograms. Gates and the aggregate decision are independently recomputed. There are1,024actual new optimizer updates; reused controls have zero and Arban has zero model queries.

`research-archives/studio-dense-history-v211/recoverable-v211.tar.gz` preserves both final complete model/optimizer/source/dense-generator states, both original parents and the frozen protocol. Per-run/combined/coverage/verification reports and reproducible audit/sampling/training/verification code are retained. The archive contains no corpus or user music. The completed-run guard reports zero new updates on rerun. There is no Mac latency certification or separate accompaniment-model improvement.
