# Small-subset learnability v98 — diagnostic passes, not musicality

Two fresh seeds17/29 use the unchanged v97model, vocabulary, objective, AdamW lr.001
and gradient clipping. A fixed32-example subset is selected ONLY from the5984
training rows: round-robin seven training works, SHA256source-identity ordering,
at least8observed events and unique float32neural input. No target value, prediction,
listener preference or validation score selects the examples. Three Playford works
remain one source collection; this diagnostic makes no independent-work claim.

Both models repeat the same32-example full batch for a fixed1024updates. This is
an intentional finite-mapping memorization test, NOT a fair generalization trial
against the earlier corpus-wide204updates. Checkpoints0/204/1024were frozen before
training. No early stopping, best seed, new architecture or tuned learning rate.
The subset majority-interval baseline is15.625%.

| Seed | At204: subset pitch | At204: all four targets jointly | At1024: subset pitch | At1024: joint | Final held-out pitch |
| --- | ---: | ---: | ---: | ---: | ---: |
|17|90.625%|68.75%|100%|100%|13.45%|
|29|96.875%|84.375%|100%|100%|14.05%|

Final physical decoded pitches, principal/grace role, written duration and summed
wait match all32source targets for both seeds. Embedding, role, GRU and output-head
gradient norms are positive at the recorded updates; parameter L2change exceeds21.
Thus basic feature/target wiring, gradient flow and optimizer can learn these known
mappings. This does NOT rule out every implementation problem, show sufficient
capacity for the full corpus, establish convergence at204updates, or prove learned
composition. Held-out accuracy remains poor. No audio, rollout, copied-melody
product, music-quality claim or Studio candidate is produced from these weights.

The full training corpus has5901unique float32neural input sequences among5984
records. A majority lookup on exact neural features matches99.866%of training pitch
labels. This is a descriptive empirical lookup statistic, not a model performance
claim. Physical-anchor feasibility masks contain additional policy information;
the number is not a proved upper bound for every decoded policy, nor evidence that
a finite generalizing model can or should simply memorize all examples.

All402Python tests passed. Three new tests verify training-only deterministic
selection, target-value independence, duplicate-input exclusion and insufficient
subset rejection. Source identities, record hashes and unique inputs reproduce;
four saved snapshot metrics and both final source-pitch reconstructions verify.
All gradient groups remain connected. Two final optimizer/RNG checkpoints and all
four model snapshots are preserved with hashes. Training took53.6seconds on this
CPU,2048totalupdates, not a Mac inference-latency benchmark. Personal research uses
the same mixed CC BY-SA/Public Domain material; no production/commercial admission.

```
python scripts/diagnose-learnability-v98.py
python scripts/verify-learnability-v98.py
```

Use research Python and a fresh run workspace. Metadata explicitly marks these
weights DIAGNOSTIC_MEMORIZATION_ONLY_NOT_MUSIC_MODEL and installable=false.
Installed Studio remains unchanged.

Decision: continue both genuine full-corpus expanded_target checkpoints with
restored optimizer and exact sampler state, rather than restarting another short
204-update pilot. Freeze512/1024milestones and compare train fit, untouched
validation works and raw source-free rollouts. The tiny-subset result justifies
this training-budget diagnostic; it does not promise longer training will fix
musicality or justify deploying memorized source material.
