# TRAIN-only trajectory objective audit v34

Before another training objective is chosen, audit the v33 fixed/refreshed final weights on the first32 source-selected TRAIN contexts per repertoire (96/seed). Use all three paired seeds and fresh24-event greedy own-model alternatives from the same source prefix, each path evaluated under its own prior events. No test-context mining, invented source labels on divergent states, model updates, or inference correction.

Record both absolute source-minus-generated log probability and reference-relative change in that margin, for pitch and all four heads. Reference is each seed's frozen v32-final checkpoint, as in v33. Tabulate descriptively by touching same-pitch run>=8 and touching two-distinct-pitch alternation>=8; retain genuine source repetitions and source strata. Those thresholds are diagnostic strata, NOT musicality labels, training targets, or runtime restrictions. The preceding prefix transition is excluded; held notes are single attacks and a rest breaks touching runs.

Important limitation: own-model greedy trajectories are selected for high local probability, so a lower source likelihood is expected in some cases and is not by itself proof of a faulty implementation, poor musicality, or a better objective. A reference-relative preference gain also does not imply that source likelihood exceeds generated likelihood. Neither score is a calibrated human quality judgment. These are TRAIN diagnostics, not independent generalization evidence. No listening certification, commercial clearance, Studio change, or new installer.

Status: completed. Preserve all per-context labels, structural statistics, four-head margins and checkpoint/data hashes in seed reports. The outcome can invalidate an overly strong interpretation of the current training score, but cannot uniquely identify the cause of model collapse.


## Results and interpretation

All six seed/arm audits completed; each has96fresh generated alternatives (32/style). The288observations/arm reuse96source contexts across3seeds, not288independent pieces. See the summary report for pooled descriptive counts and seed reports for complete provenance and generated event attributes.

Refreshed arm: touching same-pitch runs>=8 occur in12/13/8of96contexts for seeds42/43/44. The maximum is24in every seed. Exactly24same-pitch attacks occur in5/5/3contexts; one source context per seed has8genuine touching identical notes, so repetition flags cannot simply become bad-labels. Excluding that source stratum leaves11/12/7generated>=8cases whose source path has<8same-pitch attacks. These counts describe mismatch, not human-quality labels or a blanket prohibition on repeated notes.

Touching two-distinct-pitch alternations>=8 occur in9/13/8refreshed contexts; maximum lengths24/23/24. The model has not simply solved horizontal structure by avoiding equal adjacent pitches.

For refreshed seed42and43, ALL96source-versus-fresh-generated pairs have positive reference-relative joint margins; seed44has93/96. Nonetheless, long repetitive structures coexist with this proxy success. Source raw joint and pitch log likelihood are lower than the greedily selected generated path for all96pairs in all6seed/arm audits. This is not an implementation error: greedy paths are locally high-probability by construction, and reference-relative gains do not require raw margins to cross zero. It does establish that these positive relative scores are insufficient as a loop-resolution acceptance criterion. TRAIN sampling bias and absence of human judgments prevent musical-quality conclusions.

Next experiment rationale: compare reference-relative preference optimization against directly normalized per-event source-minus-generated likelihood margins, with matched positive imitation and ordinary source next-event CE. Refresh negatives from current TRAIN-only states and preserve all natural source repetitions. Direct margins also remain a weak corpus proxy, so they must be tested against matched source-only control and examined for entropy reduction, source-match loss, moved loops and two-note oscillation. Do not substitute an absolute-score criterion at inference or assume the changed training loss is musicality. No such training is claimed as completed in this audit.

Verification: four new diagnostic tests cover prefix exclusion, touching attacks versus held notes, rest boundaries, two-distinct-pitch alternation versus monotone scales and input immutability. Original model weights unchanged. Audit scripts execute with strict state loading and manifest verification. No installer or Studio changes.
