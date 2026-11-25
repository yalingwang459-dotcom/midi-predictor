# v283 accepted-state incremental equivalence

2026-11-25. Zero training updates; no Studio integration or musicality claim.

Two fixtures (same3 and first real prefix), two per-request seed streams, 24 sequential acceptances each: 96 native complete note pairs exactly match between full reset/replay and continuous native feed. Each accepted pair feeds both NoteOn and matching NoteOff. Both instances strictly load identical checkpoint tensors. Per-request RNG is reset identically for the paired comparison; this differs from the v282 quality benchmark schedule and does not supersede its failures.

Exploratory one-thread server CPU timings: incremental P50 13.11ms, P95 16.44ms, max 23.55ms; full replay P50 158.55ms, P95 261.87ms, max 282.87ms. No declared warmup; excludes initial prefix, imports/load, UI, IPC and audio. These are not minimum-Mac or end-to-end measurements, nor quality improvements.

Initial attempted module deepcopy was rejected by Torch non-leaf tensors before sampling. The working experiment constructs two modules and strictly loads the same state instead; no failed experimental samples were discarded.

This verifies accepted-state caching only. Preview/cancel/undo/edit rollback, cache invalidation, RNG isolation and UI clock conversion remain unverified. Next implement and test those transactions before considering Studio integration; do not use recurrent buffers alone as a complete snapshot.

Evidence: `scripts/verify-notochord-incremental-v283.py` and `reports/notochord-v283-incremental.json`, including all 96 native pairs. Same repetition failures from v282 remain unresolved; no model or pitch repair changes.
