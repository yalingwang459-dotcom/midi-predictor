# Candidate-boundary encoding v65

User's fixed A/B judgments: prefers v64 on F5 and C4D4C4, but v61 on C4D4E4 and calls v64 mechanical. Preserve both; none of these three prompts or judgments becomes a training preference label.

Observed second-group v64 retrieves one32-note source excerpt (pop:四季歌). It has multiple note durations, so “mechanical” cannot honestly be reduced to one-duration monotony. Current forward candidate GRU represents a whole32-note future only by its final state; losing its entry contour is a plausible hypothesis, not a confirmed listener diagnosis.

Compare384matched source-only continued-forward updates with a two-ended candidate encoder. Keep original forward GRU; initialize a separate reversed-candidate GRU from the original. Project concatenated final states to64dimensions. Warm projection assigns original forward weights and zero reverse weights, so evaluation embeddings initially match v64 exactly; reverse-side contribution must be learned. Context encoder,32-note source memory, source sampling/loss/optimizer, source-preserving transposition and inference rules remain unchanged. Training seed65042,384x48batches per arm, AdamW1e-4, warm v64. No output rewriting, repeat penalties, forced leaps or personalized label fitting.

Candidate database futures are encoded with knowledge of their own source contents; user context never reads actual future notes. Training uses genuine paired source prefixes/futures. Train/validation work IDs are checked disjoint. Compare96accepted notes on all49frozen prompts, fixed-resolution cycle audit, actual source-pair matching, and the same three listening starts. No promotion without rechecking positive groups1/3 and mechanical group2. Do not equate a test pass or retrieval score with music quality. No Studio update.

## Observed result and listening gate

Both384update arms completed with identical source-sampling hashes (768updates total). Both produced valid96-note outputs on49frozen prompts, without24same. The fixed8-event resolution cycle audit (including periods8/16/24/32notes and uniform transpositions) flags two continued-forward cases with at least three cycles, zero for the two-ended candidate. This is limited validation evidence, not a universal guarantee. Median identical-duration run6to5, but maximum32to33; no claim every sequence improved.

On192eligible held-out works, true-source continuation matching changes12/192to15/192, mean reciprocal rank0.1647to0.1770. Small exploratory differences do not establish aesthetic significance. All308Python tests pass, including warm-start embedding equivalence and reverse-projection gradient checks.

Fixed32-suggestion A/B recordings compare retainedv64 against the two-ended candidate, with unchanged2918entry source memory, same3prompts,100BPM,SF2,shared gain, no source note edits. All MP3s decode finite/nonzero/unclipped. First-group event sequences are exactly identical: positiveF5behavior is retained for that diagnostic. Second and third groups retrieve different source excerpts, and both require listener review. Neither the second-group mechanical objection nor third-group preservation is considered solved merely because retrieval changes. A/B assignment is fixed with seed65043 and recorded in the listening key; do not select favorable samples or conceal unchanged results.

Research candidate weights and essential unchanged source memory are preserved with SHA256 metadata, not application defaults. No Studio update, Mac latency certification, commercial clearance, or musical-quality approval is asserted.
