# v273 — source alternation errors and faithfully reproduced free loops

Zero optimizer/model changes, no installation or musicality claim. All six frozen v272 endpoints, no case selection by model response. Current actual TRAIN pools only (old five works, two solo works, one horn collection, new vocal pilot). No new heldout model queries.

## Scope and parity

All309 real ABAB suffixes followed by an actual source successor: 280 source exits from the alternating pair,29 continuations. Old79/3,solo7/4,horn186/22,vocal8/0 (exit/continue). Genuine musical alternation/trills are retained; source exit is fidelity to that score, not proof that another musical choice is invalid.

Each source query uses requested16 causal notes. All1,854 source-model queries agree with native cached route within established2e-5 tolerance and exactly on pitch classes. All1,728 saved free-rollout events (six endpoints ×12sketches ×24events) are independently regenerated from the frozen model five-head output and raw decoder, including pitch,onset,duration. This verifies the saved research trajectories, not the behavior of the user's installed app or a runtime music-quality result.

## What changed

| Seed | Endpoint | Source exits wrongly continue /280 | Source exact exit pitch /280 | Genuine continued alternation correct /29 |
|---|---|---|---|---|
|17|uniform|24|124|8|
|17|position-only|23|130|8|
|17|covered|21|132|8|
|29|uniform|26|121|2|
|29|position-only|29|122|3|
|29|covered|28|122|3|

The seed17 interventions introduce an Alternating8 `descending4` case despite slightly improving aggregate teacher-forced source exit fidelity. Thus the new loop is not explained simply by global teacher-forced AB exits becoming worse. Source-level errors still exist, so generation-only context drift is also not a complete explanation.

In covered17's actual generated MIDI40/43 loop, five native queries at steps19–23 choose another alternating pitch with probabilities **0.2128–0.2884**. Each is the largest single interval class, not majority probability. The uniform17 endpoint briefly visits the same pitch pair and then leaves it. The tested intervention changes this finite trajectory from a transient alternation into a loop long enough to trip the frozen flag. These24-event observations do not prove an infinite stable attractor.

Both signed interval patterns +3,-3,+3 and -3,+3,-3 occur in source data (15 and43contexts). For covered17, source exits with those patterns wrongly continue in7/13 and4/40cases. The free loop persists in both directions; matching just pitch intervals does not match complete musical context.

No free AB query has an exact match to any real source query's final4executed embedded inputs under this finite screen (timing,phase,durations and relative tokens included). This does **not** certify full-state out-of-distribution status, missing all training support, or sole causal involvement of timing; it is only absence of exact local matches in309ABsource contexts. Full source histories differ from full generated histories. No invented successor labels are assigned to free contexts.

## Verification and implications

Independent trace checks reconstruct all source targets, pattern matches, counts and saved-prefix provenance. Five AB predicate boundary tests distinguish actual alternation from all-same or nonalternating notes. Reports and compressed decisions preserve all finite comparisons.

The two problems coexist: some real source exits are mispredicted, and self-fed raw modal choices can sustain additional loops. Earlier categorical-sampling trial v241 reduced some flags but worsened jumps/timing; earlier trajectory contrast and PCGrad trials failed too. This audit does not justify replaying those as new solutions, adding a repeat cap, or calling arbitrary sampling musical. Future interventions need matched source-fidelity and rollout retention tests together; neither source accuracy alone nor removing one24same-pitch case is sufficient. Studio remains untouched.
