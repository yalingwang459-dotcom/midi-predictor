# v291 matched aggregate repeat/exit objective: rejected

2026-11-25. Actual pitch-head training only; no Studio/backend/installer update, no inference gate or forced exit.

## Frozen design

From original parent, two seeds17/29, two arms: CE control and CE+0.5BCE repeat/exit. Both use v289all-source features and identical row draws: batch48 with12genuine repeats/12exits/24background,64AdamW updates,lr1e-4,clip1,evalmode. Only pitch projection weights change; embeddings/recurrent/shared/rhythm parameters frozen. Features include GOLD source target velocity/time, so source metrics are conditional diagnostics, not raw next-note quality. Validation is reused vocal development, unknown Lakh overlap; not independent final holdout or solo instrumental evaluation.

For first24repeat rows, aggregate logit = logit(previous pitch) - logsumexp(all other pitches). Binary label1for genuine continuation,0for exit. Added BCE operates during training; native decoding, constraints, temperature and sampling remain unchanged. New loss does not choose a correct exit pitch; standard pitchCE remains present. Aux weight0.5 and fixed final64declared before outcomes; no threshold/weight/seed selection.

256actual optimizer operations:128CE control replication of v289 plus128new-objective updates. CE-control heads must be hash-identical to v289, so controls are replication, not new independent treatment evidence. Verification replays all256operations exactly, checks matched row draws, source metrics, all384native pair structures/flags. Verification replay is not additional candidate training. No independent native generation rerun in verifier.

## Results

Validation exact exits, seed17/29: control5/62,6/62 ->treatment5/62,4/62. Wrong-same exits48/48 ->48/50. Genuine repeats55/63,57/63 ->55/63,56/63. Background357/1115,345/1115 ->349/1115,334/1115. Target NLL worsens on all validation cohorts versus control. Native four fixed trajectories perhead allfinish24notes; botharms/bothseeds retainSame8on same3/stream17, while other three have noSame8/alternating8. No full76case test or new listening evaluation run after these failures.

Reject both treatment heads; no improved music or solved repetition claim. Four head/optimizer caches are outside Git with hashes, NOT backed up by this commit. Original checkpoint retained. Reports preserve protocol, losses, draws and native events.

Repeated frozen-feature/head-only variants v288/v289/v291 have not solved source exit generalization. This limited result does not show all auxiliary objectives or contextual training fail. Next change the trainable context representation or obtain new appropriate instrumental source coverage under a fixed comparison, rather than blindly extending this head-only loss coefficient search. Preserve genuine-repeat retention and raw loop diagnostics; development reuse must not be called an untouched final test.
