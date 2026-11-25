# v289 expanded-background pitch-head adaptation

2026-11-25. Fixed matched continuation experiment from the original pretrained parent, not v288 final weights. Zero Studio/backend change or automatic promotion.

Only experimental training factor changed from v288: background pool64 ->4,488source rows. All113genuine-repeat and173exit training rows unchanged;12/12repeat-category draws per update are checked against v288row-for-row. Background draws remain24per update. Two seeds17/29,64AdamW updates each, batch48,lr1e-4,clip1, same pitch-only head, frozen gold-time/velocity conditional features, model.eval, fixed final checkpoint, no decoding/temperature/repair change. Not equal epochs or unique-example exposures. Larger pool does not mean all4,488targets are actually trained in64updates.

Compute frozen features for all6,014v286rows, keeping target events outside recurrent history.12native-prefix comparisons validate batched state; the comparison checks all539previous cached feature vectors for consistency. Evaluate parent and both v288/v289heads on the same full partition (train4,774/validation1,240). All previously admitted group, rights and reused-vocal/pretraining-overlap limitations remain. Conditional source accuracy with gold time/velocity is not raw next-note quality.

All128new optimizer updates are replayed exactly by verification. This replay is verification, not128additional experimental updates. Model heads and optimizer states remain external cache only, not Git-backed. Native diagnostics use the same four fixed trajectories perhead (same3/firstreal, two original sampling streams),192pairs total; structure/flags independently verified, not full76-fixture evaluation or independent music listening.

See `reports/notochord-v289-comparison.json` for like-for-like source comparison, `reports/notochord-v289-adaptation.json` for training/native traces, and `reports/notochord-v289-verification.json` for optimizer replay. Results and disposition are recorded below after verification.

## Verified results: reject both heads

On identical full validation rows, parent genuine repeat accuracy46/63 ->v28843/44 ->v28955/57. Exact exits8/62 ->7/7 ->5/6; wrong-same exits41 ->38/40 ->48/48. Background correct344/1115 ->301/310 ->357/345. v289 therefore partly preserves background and legitimate repeats but makes needed exits worse; this is not a solution. Background validation NLL also worsens versus parent despite top1 gains.

Expanded background training actually visits1,304/1,318unique targets out of4,488, not one full epoch. Same repeat row draws between v288/v289 confirmed exactly. Cached shared features are bit-identical (maximum difference0).

Raw four-fixture diagnostics: each new head hasSame8on1/4 versus v2882/4 and parent1/4; no alternating8 versus v2881/4 and parent0. More importantly parent same3/stream29 failure disappears but same3/stream17, previously passing, now fails. This is failure migration, not an established net quality gain. No replacement decoding or output correction is used. No full76-fixture extension is justified as a promotion check after these source exit regressions.

Disposition: no promotion. Keep both checkpoints as failed experimental evidence. Do not select the favorable seed or declare larger datasets generally ineffective; this is only one fixed budget and frozen-feature pitch-head objective. Next investigate whether frozen context features distinguish source exits from legitimate repeats before enlarging the same objective again. Validation has now been repeatedly examined and is development-only, not final holdout. Any next experiment must preserve source retention and unchanged raw generation checks.
