# First-pattern onset and local-edit diagnostic

2026-11-20. Read-only diagnosis, zero optimizer updates; Studio unchanged.

Replay all12 frozen prefixes in each of the four v216 final models using the actual cached five-head native decoder. Every baseline trajectory reproduces the prior full-rebuild output. Independently check each cache query against full observed-history rebuild, at all24 steps.

| Seed / hidden | Flagged baselines /12 | Edited branches with any flag / total |
|---|---:|---:|
|17 /48|0|0/0|
|17 /192|4|9/16|
|29 /48|2|3/8|
|29 /192|6|8/24|

For each flagged case, locate the start of the earliest same4/same8/AB8/equal-interval8/direction12 window. Preserve the generated history before that window. Compare an unchanged replay against four diagnostic last-note edits (-2,-1,+1,+2semitones), each followed by24 raw accepts. No runtime patch, target label or proposed musical improvement is inferred from an edited branch. Some scalar runs and repeats can be valid music; these are fixed regression proxies.

There are12 flagged baselines,60 total branches including12 unchanged replays;20/48 edited branches still trigger at least one proxy. Earliest pattern starts are zero-based generated indices: large17 [0,6,7,0], small29 [11,0], large29 [0,0,9,0,0,0]. This locates patterns within these fixed sketches, not a universal first musical error. Eight cases start at index0. It does not prove causal training failure, source novelty, or broad-style behavior.

Verification independently implements each pattern detector, checks full unchanged-branch EVENT equality, native event validity, model/report hashes and2592 cache checks with zero argmax differences. Thus these observed failures cannot be attributed to cache argmax discrepancies on the tested trajectories. No inference that every possible UI/cache bug is excluded.

Next training prerequisite: generated histories after divergence have no unique gold next-note. Do not attach original source futures to unrelated generated histories or turn these local edits into desired labels. A future rollout-learning experiment needs justified labels or a separately validated sequence objective, fixed control and unchanged acceptance checks. Do not repeat capacity scaling or call source-fit improvement musicality. Broader held-out melodic coverage is still required before promotion.
