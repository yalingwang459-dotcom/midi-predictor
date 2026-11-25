# v286 prospective adaptation corpus

2026-11-25. Data preparation only, zero optimizer updates and no Studio change.

Reused admitted old/new OpenScore vocal segments (6,728 source targets) form a prospective adaptation split by SHA256 of group identity, modulo5 validation. Entire work/collection groups stay together; collections are not split into individual songs. Additional whole-train-group quarantine checks transposition-normalized exact16-note pitch/rhythm windows shared with validation (none found). Does not clear short/near duplicates, undocumented aliases or pretraining exposure.

After requiring at least3 observed notes and strict native monophonic no-overlap conversion, 6,014 rows remain. Train50groups:4,488 background,113 repeat continuations,173 repeat exits (4,774total). Validation10groups:1,115 background,63 continuations,62 exits (1,240total). Repeat classification uses at least3same pitches at the end of observed source history; legitimate repeats are retained. 200 candidate rows fail native contract and are recorded, not retimed or flattened. Other omitted early targets have fewer than3observed notes.

Each row contains completed source event history PLUS the gold target onset/offset for future teacher forcing, and an explicit target_event_index. Only events BEFORE that index may be used as observed context for next-note inference. Do not feed target on/off into prefix during evaluation. Gold target velocity/time may be used only in explicitly teacher-forced conditional likelihood diagnostics, not raw generation comparisons. Source melody is converted at80BPM to fixed piano; not authentic instrumentation or tempo modeling.

Independent verifier checks all6,014 source pitch labels, repeat classifications, native event encodings and causal boundaries, group disjointness and exact16-window disjointness. Script/report paths share v286. Source archives and output have pinned hashes; compressed rows are archived.

IMPORTANT: These sources were used by older models. This split excludes validation from future adaptation training only; it is not a new independent final holdout. Notochord Lakh overlap is unknown. These accompanied vocal lines are not a new solo classical instrumental corpus. Finite personal-research source admission does not establish commercial checkpoint/corpus clearance. Do not claim validated musicality from this split.

Next: freeze a finite adaptation protocol with genuine-repeat retention, exit prediction and background rhythm retention. First measure source baseline, then compare raw generated failures with v282, using the same unchanged decoding and untouched source-only adaptation validation. Any new data-derived splits remain prospective, not retrospective certification. No training was performed in v286.
