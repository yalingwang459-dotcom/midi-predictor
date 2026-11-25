# v284 native preview transactions

2026-11-25. Research-only CPU adapter; no Studio/backend change, optimizer update or quality promotion.

Snapshot includes recurrent buffers, h, h_query, held notes, absolute event clock and step. Preview temporarily generates and feeds both native onset/offset, saves resulting accepted state, and restores original model and Python/NumPy/Torch CPU RNG in finally. Accept commits saved state; cancel discards it; authoritative event rebuild invalidates pending previews. Caller must serialize model access and manage independent sampling RNG. CUDA RNG/concurrency are outside scope.

Paired test uses the same two fixtures and per-request seed schedules as v283. For 96 sequential accepted pairs, preview is exactly equal to reset/full replay, cancel preserves all tracked runtime state and RNG, a repeated preview reproduces the same events, and accepted state equals the replay model. Twelve undo/redo rebuild checks reject stale suggestions. An injected exception after onset but before offset tests rollback. Full traces are in `reports/notochord-v284-transactions.json`.

This implements a research transaction primitive, not a GUI workflow. Rebuild tests cover shortened-history undo followed by redo; arbitrary GUI edits, UI event-to-note timing, process communication, device latency and independent RNG-stream lifecycle still need integration tests. No inference rerolls, pitch changes or repetition limits are added. The v282 nine-repeat and alternating-loop failures are unchanged.

Next prioritize raw musical failure analysis and evaluation beyond four engineering trajectories; do not claim state correctness improves musicality. Source/corpus rights and actual Mac performance remain unqualified.
