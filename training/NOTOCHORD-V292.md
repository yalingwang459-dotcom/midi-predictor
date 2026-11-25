# v292 recurrent context versus head-only adaptation

2026-11-25. Fixed small-budget experiment, no Studio/backend/installer changes or music-quality promotion.

## Design and scope

Two original-parent arms ×seeds17/29 ×32updates =128new optimizer updates. Batch8 with2genuine continuations/2exits/4background drawn from v286train only. Exact source row draws match paired arms. AdamWlr1e-5/defaultweightdecay,clip1,model.eval (no dropout), no checkpoint or seed selection. Control changes pitch output projection; treatment changes two-layer GRU recurrent parameters plus pitch projection. Embeddings, initial state, shared h_proj and other output heads frozen. Neither arm uses the v291 auxiliary loss. This is a new small matched budget, not an isolated comparison to previous64step/batch48/lr1e-4trials.

Training computes recurrent representations differentiably from native start token and only observed complete events before target_event_index. Pitch CE still conditions on GOLD target velocity/time and fixed piano, matching previous conditional source objective. No target pitch or target onset/offset is fed as a recurrent input. Variable-length contexts are right-padded, and the last genuine observed state is gathered before padding. This changes recurrent context learning, not just a cached feature/head. It does not establish raw generation benefit.

Frozen development evaluation uses same189v287rows:63genuine repeats,62exits,64hash-selected background, allwork groups excluded from adaptation training. Training pools have113/173/4488source rows; this small run does not exhaust pools. These are repeatedly used vocal development sources, unknown Lakh overlap, not an independent instrumental or final music test. Finite personal research scope only; no commercial weights clearance.

Checkpoint contains only changed tensors, paired with pinned original parent; optimizer/RNG stored separately. Both remain external cache, not Git-backed. Rhythm head parameters stay fixed but changed recurrent context can change all sampled event distributions; rhythm retention is NOT certified by this experiment.

Four original raw native trajectories per trained run (same3/firstreal, two original sampling streams), unchanged vtip sampling/support and no inference repairs. These are small diagnostics, not full76case evaluation or listening acceptance. Source improvement must accompany genuine-repeat/background retention and raw loop tests; no automatic promotion.

Verification replays actual optimizer draws/updates, compares checkpoint tensors and exact source outputs, checks paired draws and parent v287source agreement. Native pairs/flags structurally checked, not independently regenerated in verification. Verification-only replay steps do not count as new experimental candidates.

## Outcome: reject context treatment

Parent validation:46/63genuine continuations,8/62exact exits,41wrong-same exits,17/64background. Head-only seed17/29:46/46genuine continuations,8/5exact exits,41/41wrong-same,17/19background. Context+head:60/56genuine continuations,6/6exact exits,51/49wrong-same,16/16background. Thus improving continuation retention accompanies worse needed exits and background retention versus original parent. One seed improves exact exits versus its weak head-only control, but neither improves versus parent or satisfies paired acceptance.

Raw Same8in four fixtures:head-only2/4and1/4;context2/4both, with failures on bothsame3streams. Parent previously1/4. No alternating8in these small checks. Both context treatments fail; no full76case expansion or new audition packaged. Do not state all context training fails:32updates,batch8,lr1e-5and a repeat-enriched vocal source objective are a deliberately limited budget, not convergence or independent instrumental evaluation.

The next useful change should address appropriate independent instrumental source coverage and source objective bias, rather than treating more updates of this repeat-enriched objective as an improvement. Do not force pitch exits, select a favorable seed, or update Studio on this evidence. Preserve both genuine continuation and actual exit tests. Frozen rhythm parameter retention still does not certify output rhythm preservation.

Trainable parameters:head-only1,118,849;context+head12,141,185. Per seed, unique training rows actually visited:repeat continuations49/53 of113;exits50/56 of173;background126/128 of4488. This is not complete-epoch learning.
