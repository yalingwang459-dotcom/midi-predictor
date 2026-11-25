# v282 pretrained native Notochord baseline

2026-11-25. Research only: zero optimizer updates, no Studio update, musicality and Mac latency unqualified.

The public 213,035,415-byte checkpoint was downloaded and checked locally. SHA256: `3959a4ce6a7f47038e98f1d2a6653a4c23b817f69cec407cb78c1f9ccde16c85` (our artifact pin, not a publisher-authenticated digest). Source revision `a17ddd350e7fe45271b21f0e16672e3abfadb5f0`. Reviewed core imports bypass upstream app initialization and permissive loader. Scoped NumPy data-type allowances retain weights_only=True; strict state loading has no missing/unexpected keys or shape mismatches. Actual model: 17,744,100 parameters. Safetensors export is tensor-identical and strictly reloadable.

Large original and exported weights are cached outside Git at `/workspace/pretrained-model-cache/notochord-v282/`. They are NOT backed up by this repository. Download metadata permits redownload if the public release remains available. Source MIT license does not establish checkpoint/corpus commercial clearance.

## Fixed diagnostic

One checkpoint, two sampling schedules (not two trained models), 12 synthetic and 26 real historical TRAIN prefixes: all 76 trajectories generated 24 complete native NoteOn/NoteOff pairs, 1,824 pairs total. Native single piano with maximum polyphony one; all pitches allowed, no repeat caps, rerolls, pitch forcing or fabricated duration. END probability recorded without stopping threshold. Every request resets and replays all native accepted events. Input clock ends at last note offset, unlike prior onset-delta models. Prior argmax and this sampler differ; improvements cannot be attributed solely to weights.

52 real-prefix continuations: zero Same8 but one alternating two-pitch loop. Synthetic schedule29: one same-pitch run of NINE and one alternating loop. Other schedule17 flags are zero; all direction12/constant-step8 flags zero. This does not establish musicality, generalization or corpus independence. Independent verification reconstructs all pairs/times/flags; four trajectories (96 pairs) additionally reexecute with exact native event matches.

One-thread Linux AMD EPYC 9V74 server, three warmups: reset + full replay + two samples + validation P50 174.43ms, P95 273.03ms, P99 304.06ms, max 477.65ms. Excludes imports, checkpoint load, GUI/IPC/audio. Core/checkpoint load ~1.02s with Torch imported; RSS afterload ~299MiB, peak ~494MiB including checkpoint temporary data. No minimum-Mac or complete-app latency guarantee.

[Four raw auditions](research-archives/notochord-v282/listening/listen.html) contain input then 24 generated notes for same3/step4, both schedules, including the nine-repeat failure. GeneralUser GS rendering, no accompaniment or pitch/rhythm repair. Posthoc illustrations, not blind listening assessment; no human quality rating claimed.

Scripts, reports and compressed native traces preserve reproducibility. Next: accepted-state incremental equivalence, followed by full preview/cancel/edit transaction correctness, wider failure diagnostics, listening and actual Mac measurement before integration. Recurrent buffers alone cannot restore all hidden/query, held-note, clock, step and RNG state. Do not describe inference validation as new training or a repetition cure.
