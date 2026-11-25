# v272 — fixed coverage with target-matched context ablation, rejected

**1,024 actual new optimizer updates**, two new arms × two seeds × 256. Two byte-identical v269 expanded controls reused (512 historical updates), not retrained or selected for favorable results. No inference repairs, installation or musicality approval.

## Frozen design and verification

Same v240 GRU48 parents, shared vocabulary and five-head source CE, AdamW0.001/clip1, batch60, raw argmax. Same old/new independent RNG draws as v269. Every arm preserves48legacy + first10uniform new-source queries. Last2 new-source positions are replaced with a fixed hash-ordered cycle through **all29 actual repeated-suffix source positions** (16 exits /13 continuations).

`scheduled_positions` keeps the original slot's requested history length. `covered_context` uses16 for the identical scheduled source targets. The two arms differ only in these scheduled lengths; versus uniform control, target frequencies also change. Complete observed notes and actual source successors remain unchanged. All29 source contexts are visible with at least four notes in the first15updates of the covered schedule. No fabricated labels, joining across gaps, repeat caps or output selection.

Actual replay reconstruction: covered seed17 sees294 exit /255 continuation queries with >=4 notes; seed29 sees295/262. Every one of16exit and13continuation positions is covered. Position-only arms see162/155 and178/174 such queries, also cover every position by the end. Uniform historical controls saw15/30 and17/40 visible queries, covering only8/9 exit positions. More appearances do not create more independent music examples.

Schedule tests verify identical first10 uniform slots and scheduled target identities, source-note immutability, real successor labels, runtime parity and future-note invariance. All6 endpoints and2 parents, optimizer/RNG states archived; optimizer counters and unchanged initial controls verified. Old source/rights/finite dedup limitations retained. New target exposure is a bounded personal research trial, not commercial model clearance or instrumental music validation.

## Results

Source-only diagnostic uses all29 actual contexts with requested history16. Values below are uniform → position-only → covered:

| Seed | Actual exits wrongly predicted as repeats /16 | Exact exit pitch correct /16 | Actual continued repeats correct /13 |
|---|---|---|---|
|17|13 → 8 → 6|1 → 2 → 3|13 → 13 → 11|
|29|14 → 13 → 11|1 → 1 → 2|11 → 11 → 11|

Coverage/context changes improve this finite source diagnostic, especially seed17, but fail source continuation retention for seed17 and do not establish musicality/generalization. Exact exit pitch remains poor. The source gate frozen before training requires both seeds, fewer wrong same predictions than both controls, no lost continuation accuracy or exact-exit accuracy versus uniform.

| Seed | Endpoint | Same8 cases /12 | Alternating8 cases /12 | Direction12 cases /12 |
|---|---|---|---|---|
|17|uniform|0|0|9|
|17|position-only|0|1|11|
|17|covered|0|1|10|
|29|uniform|1|0|10|
|29|position-only|0|0|9|
|29|covered|0|0|10|

The uniform seed29 `same3` 24-F4 failure no longer triggers Same8 in these new endpoints. This limited case resolution does not solve repetition: seed17 introduces a real MIDI40/43 alternating loop in `descending4`, shared by both intervention arms, after a long descending passage. Directional runs remain. New-source pitch accuracy also does not meet frozen gain requirements (covered27.39%/25.05% versus uniform27.95%/26.74%). Both seeds fail the inherited generic gates; final candidate rejected regardless of source gain. No threshold relaxation or checkpoint choice.

## Implication

Actual source exposure was one factor in the tested source errors; it is not sufficient to repair continuation. Prior replay failures remain consistent with this limited benefit and free-rollout regressions. Do not claim that coverage, another epoch, or disabling repeats solves musicality. Next work must distinguish why correct source-exit learning fails to preserve sustained melodic development, while preserving legitimate repeated notes. No promised cure or automatic Studio update follows from this report.
