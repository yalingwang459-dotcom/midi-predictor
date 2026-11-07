# Frozen loop probes and compact attention comparison v100–v101

## Frozen repeated-note probes

All13final v99same24failures from BOTH seeds were probed, without training or
changing generation. Queries occur one and sixteen steps into each first same24
window. Every probed full-prefix top choice is the same pitch (26/26queries).
Average same-pitch softmax mass is40.7%for seed17and42.2%for seed29. Eighteen queries
still have more than one distinct pitch in context older than the last8tokens.
Truncating to8tokens retains same-pitch top choice in22/26queries. The truncation
is an OOD sensitivity probe, not a correctness label or proof of a sole cause.
This establishes attractors despite some varied older context; it does NOT prove
that GRU memory is the only issue or that attention will solve musicality.
All source/model hashes and generated pitch choices at the queried steps verify.

## Architecture hypothesis and fair control

A compact causal attention encoder replaces the GRU while keeping the SAME5984
training targets,1673validation targets, source features, meter replay, relative
pitch, vocabularies,1024updates, batches/order per seed, AdamW/loss/clip settings
and21frozen96-attack greedy cases. Existing properly resumed GRU1024controls are
retained, not retrained or overwritten. The common pitch/role/output modules have
exactly the same initialization as the reconstructed GRU seed. Encoder parameters
necessarily differ; this tests an architecture bundle, not an isolated universal
claim about attention mechanisms.

Formal attention: input30→32, one causal4-head layer, FFN69GELU, zero dropout,
fixed sinusoidal positions, norm32, output projection48, original next-attack heads.
It has29079parameters against29090for GRU (11difference,0.038%). Future masking,
padding/prefix equivalence in ACTUAL no-grad inference, shared initialization and
near-equal capacity pass unit tests. All input is observed past; the model still
returns one next attack. No source-future retrieval, repeat penalty, forced motion,
new sampler, note correction or source timing oracle is added.

A capacity sanity test initially found an estimating error: the draft FFN64model
had28754parameters, exceeding the intended1%capacity-gap check. I started that
trial before inspecting the failed test. It was interrupted (exit130), its one
partial weight/optimizer snapshot, source, protocol and log were retained under
`attention-context-v101-aborted-capacity`, and it is EXCLUDED from conclusions.
FFN69was chosen to match capacity, then all structure tests passed before the
formal trial started in a fresh run folder. This correction was not selected by
validation performance. No old user model/checkpoint was removed.

## Complete formal results

| Seed | Encoder | Updates | Train pitch | Validation pitch | Same24 /21 | Pitch cycles >=3 /21 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
|17|Attention|204|31.20%|17.69%|12|21|
|17|Attention|512|35.93%|14.52%|16|21|
|17|Attention|1024|42.10%|15.78%|16|21|
|29|Attention|204|29.41%|17.69%|11|21|
|29|Attention|512|33.67%|17.45%|9|21|
|29|Attention|1024|39.37%|15.12%|17|21|
|17|Frozen GRU|1024|47.34%|24.69%|5|18|
|29|Frozen GRU|1024|47.88%|26.30%|8|17|

All formal attention126trajectories complete96attacks without UNKNOWN stops or
physical MIDI-edge hits. At the predeclared1024endpoint attention gives33/42same24
cases versus GRU13/42, and42/42short-cycle cases versus35/42. It is a regression,
NOT a new successful model. The original GRU is preserved; attention is not
installed, promoted, offered as improved-music audio or packaged. The model family
as a whole is not disproven: this is one small shallow configuration, two seeds
and the same small reused validation cohort. It does disprove treating this
particular encoder substitution as an improvement under the tested conditions.

## Preservation and verification

406Python tests passed. The three new tests cover causal future isolation,
padding/truncated-prefix equivalence and initialization/capacity. Formal source
and validation hashes/roster, shared initialization, all1024batches and exposure
counts reproduce. Every saved milestone's train/validation metrics reproduce;
18saved-weight trajectory replays match exact events. Optimizer step counts and
all weight/resume archive hashes verify. Six formal snapshots and optimizer/RNG
states are saved, separately from the aborted trial. No installed Studio changes.
Formal attention training took120.5seconds on this CPU,2048newupdates; no baseline
Mac latency certificate is claimed. Mixed CC BY-SA/Public Domain sources remain
personal research, not production/commercial corpus admission.

```
python scripts/probe-loop-context-v100.py
python scripts/train-attention-context-v101.py
python scripts/audit-attention-context-v101.py
python scripts/verify-attention-context-v101.py
```

Use research Python and fresh run folders. All fixed204/512/1024milestones and
both seeds are retained; no best-epoch/seed/clip selection. Validation pieces were
already inspected during research and are not a sealed test;42contexts are not
42independent works. Softmax probability, source accuracy and passing tests do not
certify musicality. Repetition can be legitimate; the user's long-same-note problem
remains explicitly unsolved. Future effort should not promote a more complex name
or keep replacing small encoders without a demonstrated sequence-quality benefit.
