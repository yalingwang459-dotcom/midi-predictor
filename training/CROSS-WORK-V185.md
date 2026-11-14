# Matched two-work continuation v185

This trial asks whether additional complete TRAIN source lines improve raw next-note continuation, rather than merely fitting the original work longer. It does not provide musicality certification or an installer.

Both arms start from each v183 visible-current checkpoint (seeds 17 and 29, step 1536). Duration `3` and onset `3` are appended, preserving all existing class indices, old parameter rows and AdamW moments. The new rows have identical initialization in both arms and zero moments. These categories come only from explicitly allocated TRAIN sources. The control consequently has the same larger head sizes even though its Op50-only labels do not contain the new classes.

Each arm runs 256 updates of 64 queries, unchanged loss weights and clipping: 1,024 new optimizer updates in total. Control uses 64 Op50 source queries. Treatment uses 32 Op50 plus 32 BWV1013 queries, choosing one whole movement uniformly each step. Sampling is with replacement using a fixed separate generator. Both arms have the same step/query budget, **not** the same token/FLOP budget or Op50 exposure. This measures that source-mixture intervention, not an isolated effect of corpus size with identical per-work exposure.

Op50 and BWV1013 are two complete TRAIN work groups. The four Bach movements are one work and historically reused TRAIN material, not untouched evaluation. Reserved sets are unchanged. All inputs end at actual source attacks; generated histories never receive the original score's successor labels. Current future total duration remains masked. No bans, reranking, resampling, exit penalties or output repair are added.

## Results

| Final measure | Op50-only control | Two-work mixture |
| --- | ---: | ---: |
| Op50 TRAIN next-pitch accuracy, mean across seeds | 86.08% | 78.03% |
| Bach next-pitch accuracy, row-weighted across seeds | 13.29% | 26.75% |
| Op50 reused probes completing 160 generated attacks | 16/20 | 19/20 |
| Op50 probes containing an alternating two-pitch run of 8 | 14/20 | 18/20 |
| Op50 probes containing 24 consecutive identical pitches | 0/20 | 0/20 |
| Op50 generated-note overlaps | 79/2745 attacks | 53/3188 attacks |
| Op50 silence/onset-head conflicts | 178/2745 attacks | 115/3188 attacks |

Bach is model-unseen transfer for the control and TRAIN fit for the treatment; their Bach accuracy comparison is **not** heldout generalization. The apparent timing improvements do not establish musicality. Early stops change exposure: in the 15 paired Op50 probes where **both** models complete 160, cycles occur in 13 control versus all 15 treatment probes. Thus higher completion does not explain away the failure to reduce cycling.

Additional whole-movement-prefix rollouts use two fixed prefixes per movement, eight per model, 32 total. These are reused source probes, not new independent pieces. Raw events, decisions, error stops and counts are in `reports/cross-work-v185-bach-rollouts.json` and the archive. Even on these added sources, repeated cycles remain. No aesthetically approved candidate is claimed.

## Reproduction and retention

Run `scripts/train-cross-work-v185.py`, then `scripts/verify-cross-work-v185.py` and `scripts/audit-cross-work-v185-rollouts.py` with the research Python environment. The training command recognizes a complete result and adds zero further updates. All four runs retain both step1664 and step1792 model/AdamW/RNG checkpoints. Verification replays the final 128 updates per run and original 40 Op50 raw rollouts; these 512 replay updates do not create additional trained candidates. Existing 650 tests pass.

Decision: **NO PROMOTION**. Extra source fitting is real but the intended cycling/musicity goal is not met. More rounds on these same two works are not justified as a cure. Next source work should broaden independently grouped whole melody lines and establish an explicitly frozen composer/work-level development split before another corpus experiment. Maintain original reserved sets. No Studio/backend replacement, installer, runtime repair, background job or latency claim.
