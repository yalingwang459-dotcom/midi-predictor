# v307/v308: train the observed-history reader with matched replay

2026-11-26. **Rejected for promotion. Studio unchanged.** Two context-reader candidates reduce short-suite loops, but neither preserves one-note source prediction. Long-suite failures remain. Numerical source scores and finite loop checks do not establish musicality.

## Fixed experiment and actual execution

The frozen original Notochord parent is reconstructed with the reviewed safe loader. Each of four runs uses the exact v306 old-replay draws: 24 Torinesi TRAIN examples plus 24 old vocal TRAIN examples per batch, balanced observed lengths 1/2/3/4/8/16. Neither old development nor whole-work Rieding enters training. Existing development is repeatedly reused; this is not a fresh final holdout or new corpus expansion. Lakh pretraining overlap and commercial checkpoint/corpus rights remain unresolved.

Two seeds (17,29), 200 updates each, compare head_control (pitch head only, LR 1e-4) with context_replay (same head plus GRU, GRU LR 1e-5). Embeddings, initial states, h_proj and other output heads are frozen. Treatment optimizes pitch CE plus 0.1 each of velocity, onset and offset-duration teacher NLL. Control auxiliary terms have exactly zero gradient to its trainable pitch head and are omitted from computation; scalar loss curves are therefore not directly comparable. No inference caps, forced pitch changes, rerolls or decoder changes.

There are 800 actual main optimizer operations: 400 control and 400 context updates. Four earlier smoke updates were discarded. The joint causality check makes no optimizer updates. Smoke timing selected four training threads before main outcomes; native generation uses one. This control is not asserted to be an exact replication of the earlier one-thread v306 execution.

## Correctness and measurement

Packed observed-history features agree with cached/native features within 1.35e-6. Primary pitch reads the state before the gold next onset. Perturbing gold future pitch/time/velocity/duration leaves pitch logits exactly unchanged. Gold earlier autoregressive fields enter only their appropriate auxiliary teacher likelihoods. Recurrent gradients are nonzero; auxiliary gradient to the pitch head is zero. All teacher likelihoods are finite. Auxiliary likelihoods are base distributions, not renormalized over native supports.

The actual pitch domain is **129**: 128 MIDI pitches plus start class 128. Earlier source-score wording calling it a 128-class softmax was inaccurate; frozen historical reports and hashes are preserved. Native generation already excluded the start class. New primary source scores renormalize over 128 real pitches and also report legacy 129-class scores. Original parent argmax never selected the start class in the checked historical source rows. Two pre-training verification assertions (hardcoded domain and nonexistent attribute) were corrected before main execution; they did not change training outcomes.

## Results at the fixed final update

Counts below are next-pitch top-1 correct, separately for observed lengths 1/2/16. Vocal has 1240 targets at each length, Rieding 527. These are source prediction metrics, not listening ratings.

| Model | Vocal 1 / 2 / 16 | Rieding 1 / 2 / 16 | Primary80 Same8 / alternating8 | Short30 Same8 / alternating8 |
|---|---|---|---|---|
| Original parent | 287 / 270 / 409 | 28 / 70 / 182 | 2 / 3 | 0 / 1 |
| Head control 17 | 224 / 305 / 396 | 71 / 97 / 173 | 1 / 0 | 1 / 0 |
| Head control 29 | 208 / 309 / 398 | 55 / 96 / 172 | 1 / 4 | 1 / 0 |
| Context replay 17 | 207 / 319 / 416 | 72 / 93 / 175 | 0 / 1 | 0 / 0 |
| Context replay 29 | 198 / 325 / 416 | 65 / 80 / 183 | 1 / 0 | 0 / 0 |

Both context seeds avoid measured Same8/alternating8 on this short suite; long-suite loops remain and vocal one-note source performance worsens substantially. Thus the fixed acceptance condition fails. Neither seed is installed or promoted; do not select a flattering single seed. A finite absence of eight-note loops does not imply good rhythm, phrasing or absence of shorter repetitions. No human musicality acceptance or Mac <500ms validation occurred.

## Verification and recovery scope

All 400 control updates were independently replayed from the parent; the final 100 steps of each context run were replayed from the saved step-100 optimizer state. All 600 replayed losses, final parameter deltas and optimizer buffers match exactly. The first 200 context updates were not independently reexecuted. Source metrics were recomputed. All 10560 native note pairs were structurally checked. A separate recheck regenerates four fixed trajectories per context seed (192 pairs) exactly; the full 440 trajectories were not independently regenerated.

Atomic model-delta and optimizer snapshots exist every 50 steps in the external v308 cache; resumption requires matching protocol/hash. Private Git archives contain all four final weight deltas with SHA manifests, checked by round-trip extraction. They do **not** contain v308 optimizer binaries, intermediate snapshots, original parent or feature caches; this is not a complete workspace backup. Reconstruct the original parent using the pinned v282 safe loader, verify the manifest hashes, merge delta.safetensors by full parameter names into the original state dictionary, and load strictly. Do not use an arbitrary checkpoint or promote these research weights to Studio.

The next experiment should address the demonstrated one-note retention failure before extending training, using the existing controls and reserved evaluation boundaries. More repetitions of this failed configuration are not evidence of improvement.
