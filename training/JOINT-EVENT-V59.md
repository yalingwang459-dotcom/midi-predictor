# Joint-event exploratory pilot v59

Motivation: the listener rejected v57 for second-motion stagnation and monotonous rhythm. No installed app or candidate package is changed here.

Compare independent event heads with conditional pitch -> duration -> gap -> velocity heads. Both begin from expanded-repertoire-v46/42-expanded.pt, use seed 59042, identical 256 balanced source batches of 48 examples, AdamW 5e-5, and equal pitch/duration/gap CE plus 0.25 velocity CE. Conditional training uses actual source-event labels; inference uses its own choices. No generated continuation is assigned invented truth. This isolates conditional event structure; it is not a claim of phrase-level learning or complete musicality repair.

Before either model is queried, freeze first eligible >=8-note contexts from six distinct validation compositions per style, plus 13 cold pitches 48..84 in steps of three. Continue every prompt for 24 notes without pitch reweighting, repeat limits, or duration sampling. Record broader stagnation metrics, including same-or-second transition runs and duration diversity. The validation roster is exploratory and not an independent sealed test. A lower diagnostic count is not musical approval. Weight files remain research-only; human listening and a separate confirmation set are required before deployment.

Tests check that event conditioning affects rhythm but does not leak target pitch into pitch logits, and that both teacher-forced training and free decoding are finite. No new installer is authorized by this pilot's result alone.

## Observed result: rejected

Both arms completed 256 updates (512 total), with identical source-sampling hashes. On 18 validation compositions and 13 cold starts, mean second fraction was 67.60% independent versus 67.74% conditional. Both retained median 24 identical-duration notes and median 23 consecutive same-or-second transitions. The pilot did not materially improve musical stagnation. It is not compared as an improvement over v57, which uses a different decoder. No new package or deployment. All 297 Python tests passed, which establishes implementation checks only, not music quality.

Next hypothesis: phrase-level source supervision rather than another independent-next-event loss sweep. Preserve the single-note external interface; internally learn several future source events with causal conditioning and evaluate closed-loop phrases. Ground-truth phrase paths must come from verified unique source adjacency, not concatenated unrelated windows. Freeze confirmation works separately and retain failed diagnostic prompts. Do not start a larger run until source-path continuity and split isolation are checked.
