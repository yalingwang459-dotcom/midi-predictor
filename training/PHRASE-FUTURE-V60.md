# Source-contiguous future-event supervision v60

The v59 conditional-event pilot failed. This pilot changes the supervision horizon rather than adding an inference repetition rule. A shared 160-wide encoder predicts eight actual future source events through horizon embeddings and shared heads. Each event includes pitch, onset gap, duration and velocity. The external predictor exposes the first event only; auxiliary future heads are training supervision, not a claim that a complete phrase is planned persistently.

Use only individual already validated native-history-v51 records with >=16 observed-plus-target notes. Cut each record at a sampled position leaving eight genuine future notes and at least eight preceding notes. Never concatenate records or cross a composition boundary. Verify source files against the saved manifest, chronological nonoverlap, and disjoint train/validation composition IDs. Retain original source pitches/times. No aesthetic labels or corrected generated notes are fabricated.

Matched next-only and future8 arms use seed60042, same warm v46-expanded weights, identical source windows/cuts, 256 balanced 48-example batches per arm, AdamW5e-5, and equal pitch/gap/duration CE plus0.25velocity CE. Both instantiate the same architecture. Next-only trains horizon0; future8 averages each head loss across all eight horizons. Log source-sampling hashes to verify identical sampling. Free decoding must use the learned horizon0 embedding, exactly as training does.

Evaluate on the frozen v59 roster: 18 source-validation contexts (six works per style) plus13 cold starts, 24 successive predictions each. This reused exploratory validation roster is not an independent confirmation or sealed test. Record second-motion persistence, repeated interval patterns, pitch coverage and rhythmic stagnation. Music quality still needs listener evaluation and held-out confirmation before any deployment. No sampler, pitch reweighting, forced leap, repeat cap or app update is added.

An initial preflight process was interrupted to correct first-head inference using the horizon embedding; its directory is retained separately. No result from it is used.

## Observed outcome: rejected

Both 256-update arms completed, with matching source-sampling hashes; 299 Python tests passed. Data audit: 148835 eligible training rows from2049works, 19158validation rows from266disjointworks. Actual output metrics: mean second fraction46.14% ->26.65%, but median distinct pitches3 ->2 and median range4 ->2semitones. Both retained median24 identical-duration notes and median23 consecutive same-or-second transitions. Lower second frequency is therefore not evidence of musical improvement; the new arm collapses toward sameness. No promotion, no listening package or installed-app change. All31x24outputs were verified for pitch/duration bounds and chronological nonoverlap.

This disproves the narrow hypothesis that auxiliary future-event CE alone repairs phrase stagnation in this pilot. It does not show that sufficient phrase learning occurred or that longer training necessarily helps. A subsequent approach must change how complete source-event paths are modeled and selected, and must pass same-pitch, neighbor-motion and rhythm gates jointly; repeating this same loss for more steps without evidence is not justified.
