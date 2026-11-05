# Written-attack learning pilot v91 — all four models fail rollout checks

This is a real, isolated personal-research training experiment on v90 records,
not another source-only audit. It starts fresh: no old weights, retrieved source
continuations, repeat penalties, pitch corrections, rejection sampling or seed
selection. Quarantined source records are used for this authorized exploratory
pilot only; this does not admit them as a production/commercial training corpus.
Their historical export flag training_admitted=false remains preserved.

The protocol was written before training. Four work groups supply 4274 training
targets: JS Bach BWV1005, Giuliani Op.38 and the two independent Quantz works.
CPE Wq132/H562 and the whole BWV1006 family supply 1673 validation targets.
Movements/variations/transpositions never cross the work-group boundary. Curation
has inspected validation sources, so this is NOT a sealed test or a broad
cross-style result. The CPE examples remain a held-out composer in this pilot.

Two context views use the same 20066-parameter model, initialization per seed,
batch order, six full epochs, AdamW lr=.001, gradient clipping at 1 and 204 updates:
full up-to-64-event observed history vs only the last observed attack. Both seeds
17 and 29, and only final checkpoints, are reported. Total optimizer updates:816.
The small model embeds written pitch/role/duration and uses one GRU48 layer.
It predicts next attack pitch, principal/grace role, written duration and summed
intervening timing. Duration/wait vocabularies come only from training works;
unseen classes remain explicit UNKNOWN, never silently assigned a duration.

| Seed | Context | Validation pitch accuracy | Cases with >=24 identical pitches | Cases with exact event cycles >=3 |
| --- | --- | ---: | ---: | ---: |
| 17 | Full history | 13.09% | 21/21 | 21/21 |
| 17 | Last attack | 12.37% | 21/21 | 21/21 |
| 29 | Full history | 13.93% | 21/21 | 21/21 |
| 29 | Last attack | 12.61% | 0/21 | 21/21 |

Repeating the observed last pitch attains4.54% on these source-next labels. Full
history's small advantage over the matched last-attack models does NOT establish
musical context understanding or musicality. Role accuracy is dominated by the
mostly principal-note class and must not be read as successful grace prediction.
All 84 frozen greedy 96-attack trajectories completed without UNKNOWN stops.
Full history collapses into a single-pitch attractor in every case. Seed29's
last-attack model instead alternates two pitches; zero same24 is NOT improvement.
No model is promoted or offered for audition/installation as a better result.

Rollout contexts were frozen by seven fixed source positions in each of three
validation lines before fitting. They are overlapping cases from only two works,
not21 independent compositions. Raw events and exact cycle diagnostics remain
in the report. No random decoding change is credited as a training fix. The wait
head predicts total written duration, not rest vs skip subtype; rollout feedback
uses a generic rest, so this is not a faithful notation/performance renderer or
an installed one-note completion backend. Absolute pitch and absent explicit
meter are further limitations, not proven sole explanations for failure.

Validation:372 Python tests passed. Twelve frozen-case replays (three per model)
exactly reproduce saved event sequences, and all final weight hashes verify.
Four complete model/optimizer/RNG checkpoints were gzip-archived and round-trip
verified for later research resumption; final safetensors and metadata also remain
preserved. Research runtime was43.1seconds on the current CPU; this is not a Mac
hardware/latency certification. No Studio changes or installer.

Reproduce in research Python, in a fresh run directory/workspace:

```
python scripts/train-written-attacks-v91.py
python scripts/audit-written-rollouts-v91.py
```

Decision: do not repeat the same six-epoch command and expect a different result.
More iterations alone have not been justified. The next experiment should test
whether a relative-interval representation reduces register/key dependence while
keeping the same source groups, history ablation, update budget and raw rollout
decoder. Any self-generated-prefix training requires separate controls so its
effect cannot be confused with changing representation. No fixed forced motion,
blanket repeat limit or copied source future should disguise the failure.
