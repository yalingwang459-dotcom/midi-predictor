# v137: actual work exposure and proposed work-uniform sampling

Read-only exposure audit, no new source or optimizer step. Uses both v136wide fixed protocols and all existing explicit source split contracts. Both cached control full128slot schedules reproduce exactly at256/512updates. Source records and their original candidate metadata remain unchanged; effective admitted TRAINindices follow the later verified training protocols.

## A complete-cohort concentration, not83%of all training

The complete-line TRAINcohort has4533next-attack positions from four works. BWV1013contributes3782/4533=83.43%. This cohort occupies32/128training slots. It is **not**83%of the entire training mixture. Horn/old/repeat/Purcellstreams remain separate.

Over512updates, this complete stream supplies16384exposures per seed:

| Work | Positions | Actual seed17/29exposures | Proposed work-uniform exposures |
| --- | ---: | ---: | ---: |
|Bach BWV1013|3782|13662/13664|4096|
|Quantz Allegro|525|1898/1898|4096|
|Grieg Op5No3|119|436/424|4096|
|Foster Slumber My Darling|107|388/398|4096|

The proposed stream samples canonical-work slots uniformly, then source rows from independently shuffled complete passes inside each work, carrying tails without dropping records. Full batches stay32. No target category, motion direction, model prediction or evaluation score is read by the sampler. The other96positions are unchanged:32old+32horn+16oldrepeat-tail+16Purcell.

This increases mean per-position exposure for Grieg/Foster from about3.6to34.4/38.3and decreases Bach3.61to1.08. It can overfit short pieces; it adds neither new composers nor independent works. Canonical-work balance is not genre/collection balance or proof of a correct musical prior.

## Domain and split scope

BWV1013is unaccompanied flute; Quantz is flute with basso continuo; Grieg/Foster are accompanied vocal lines. The proposed complete stream shifts those domain counts to4096each. It therefore decreases solo-flute exposure and increases existing accompanied/vocal exposure. No neutral-style or new unaccompanied-melody-quality claim is made. Domain labels and actual per-work source fits are retained in the JSON.

All existing22101TRAINindices remain unchanged, with no duplicated index admission. Their explicit split groups are disjoint from old validation and reused v112evaluation groups. No BoismortierOp40source or new heldout group is queried/admitted. This checks the existing split IDs; it is not a new musicological audit of unrelated source families.

The old ACTIVE-MELODY-GOAL note still described BWV1013as reserved/untrained. Historical v119candidate admission and v121actual training superseded that designation. Correct the note to the existing TRAINstate, without changing a source file, admitting a heldout work now, or rewriting prior artifacts. BWV1013cannot be advertised as an unseen test/listening work for these models. The user's no-source-copying goal and all current reservations remain.

## Controlled next trial

v138will compare two new512update work-balanced runs against the immutable v136wide controls, both seeds with identical v136common initial tensors, architecture, frozen parameters, objective, total/cohort exposures and raw decoder. Only complete32source selection changes. All256/512planned treatment/control/shared96hashes are saved before optimization. Both seeds/all milestones, per-work/domain fits, genuine source repeat/exits, raw loops/directional drift/bounds and coverage must be retained. No model is installed because work averaging or source accuracy improves.

Five new sampler tests plus three existing fixed-size-batch tests pass: exact work counts, complete per-work row passes across boundaries, deterministic seeds and prefix balance, target/unselected-row independence, invalid input rejection. v138verification must reconstruct draw-by-draw with an independent deque/RNGimplementation, rather than calling the new sampler again. Fewer popular-work examples alone is not evidence of musicality, nor proof that source imbalance is the sole failure cause.
