# v271 — frozen gradient decomposition and actual source exposure

Zero parameter updates, zero optimizer updates, no new training, installation or quality claim. All four v269 endpoints remain bit-identical. This is finite source/objective diagnosis, not a proven complete cause or a new training fix.

## What the actual sampler exposed

There are 16 repeated-suffix exit positions and 13 continuation positions among 1,066 new targets. Under the actual collection-uniform/target-uniform new-source sampler, their probability mass is **1.2056% exits / 2.2225% continuations / 96.5719% other**. Equal numbers of source positions do not imply equal sampling mass.

Reconstruct the exact independent new-source RNG for each expanded arm: 256 updates × 12 draws = 3,072 new-source examples. Old-data draws use a separate RNG and are not altered by this reconstruction.

| Seed | Exit draws | Continue draws | Exit draws with >=4 source notes visible | Continue draws with >=4 visible | Distinct exit positions with >=4 visible /16 |
|---|---|---|---|---|---|
|17|30|55|15|30|8|
|29|35|68|17|40|9|

The remaining draws belong to other source patterns. Visible means the actual requested window includes all four repeated attacks, not an imagined longer context. Distinct positions are correlated source windows, not independent works. These counts describe the actual failed training exposure; they do not prove that full coverage or reweighting would improve free generation. Prior balanced replay/source-pair/gradient-surgery experiments already failed and must not be erased by this finding.

## Gradient decomposition

Use all 1,066 real targets, partitioned as above, with collection weights. At each frozen model compute group-conditional mean pitch CE gradients and full five-head CE gradients under **fixed 16-note requested histories**. Full loss matches existing pitch +0.3 role +0.3 duration +0.3 wait +0.3 delta objective. Derivative vectors are preserved; no optimizer or hypothetical step is applied. Probabilities/targets are not changed.

Expanded seed17/29 shared-parameter exit/continue pitch-gradient cosines are -0.351/-0.208. For full CE they are -0.257/-0.203. The shared exit-gradient dot product with the sampling-mass-weighted **new-source-only** total gradient is negative at both expanded endpoints (pitch: -0.288/-0.509; full: -0.982/-1.093). Thus an infinitesimal ordinary gradient step restricted to this finite objective/parameter section has an unfavorable local first-order direction for the matching exit objective. Other-source contributions are larger than continuation contributions here. It would be incorrect to attribute the conflict solely to legitimate repetitions.

This is not the actual v269 AdamW update: legacy data supply80% of queries, actual histories vary over seven lengths, optimizer state/decay/clipping matter, and the gradient is measured at final endpoints. Opposite labels can naturally induce opposing gradients; negative cosine does not establish lack of musical memory or architectural impossibility. No claim that repeating PCGrad or balancing will fix loops.

Verification reloads24 gradient vectors without pickle, recomputes shared statistics, checks source/archive digests and reconstructs both RNG exposure schedules. All model parameters checked unchanged during differentiation. Source roles/licensing and finite content-overlap limitations from v267–269 remain.

Next justified test, if undertaken: isolate actual exit-context exposure against matched controls, preserve original valid repeat examples and earlier regression gates. It must be reported as a new finite hypothesis test against previous failed replay evidence, not as a promised cure, a hidden inference mask, or successful musicality training merely because data are covered.
