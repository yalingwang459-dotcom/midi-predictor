# Fresh grouped evaluation v112

No new training, weight update, decoder modification, app integration or installer. All six predeclared final models were evaluated. None is approved for musicality or deployment.

## Source and freeze

MutopiaProject/MutopiaProject revision `2144afd6f52d56c5b6995b8b589ef1268b3139f0`: Telemann Canonic Sonatas 1/2, Mozart KV518/523, Schubert D257/498. Original edition Public Domain declarations and attribution are preserved in `source-candidates/fresh-heldout-v112/`; this is a source declaration record, not a blanket rights opinion. Six works, three collection families, three composers are disjoint from the selected models' actual training lineage. This does not claim no earlier retired research ever examined these composers.

Ten complete named lines yield 1927 observed-next-attack rows and 30 source-position-selected prefixes. Protocol, sources and roster were frozen before model outputs; model hashes were then frozen before forward evaluation. Source-only preliminary 27-prefix archive is preserved: D257 was initially unresolved, then admitted after identifying five overlapping dynamics-timeline skips in the original named voice. Notes, rests, ties, onsets, meter and phase exactly match the isolated whole melody. No model output influenced that resolution. Zero-duration layout skips are logged separately. Exact contiguous equal-pitch main-note ties merge into one attack; ambiguous ties are rejected. Original notation remains untouched.

Independent checks repeated 14 official conversions, verified 20 observer/baseline MIDI pairs, independently recompiled 10 isolated scores, and reconstructed every row and prefix. Raw compiler evidence, including original streams, is archived under `research-archives/fresh-heldout-v112/`.

Telemann is a duet leading line (the selected viola adaptation), and songs are originally accompanied vocal lines. Domain metrics are separate; these are **not certified unaccompanied solo melodies**, nor broad cross-style coverage. Prefixes within works overlap and are correlated. All source pitches agree with isolated compiler MIDI.

## Fixed experiment and results

Frozen v106 expanded final512 seeds17/29 and v111 widths48/128 final512 seeds17/29. Original raw argmax and physical MIDI support only; no repeat ban, reranking, runtime correction, retries or favorable seed selection. Full source metrics and per-work/domain diagnostics are in `reports/fresh-heldout-v112-evaluation.json`.

| Family / width / seed | Source pitch top1 | 32: same24 | 32: persistent cycle | 32: MIDI bound | 96: same24 | 96: persistent cycle | 96: MIDI bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| v106 / 48 / 17 | 30.10% | 3/30 | 4/30 | 2/30 | 4/30 | 6/30 | 22/30 |
| v106 / 48 / 29 | 30.05% | 4/30 | 4/30 | 1/30 | 4/30 | 6/30 | 21/30 |
| v111 / 48 / 17 | 29.53% | 4/30 | 5/30 | 1/30 | 4/30 | 6/30 | 5/30 |
| v111 / 128 / 17 | 30.36% | 3/30 | 5/30 | 0/30 | 4/30 | 7/30 | 3/30 |
| v111 / 48 / 29 | 29.48% | 4/30 | 5/30 | 1/30 | 4/30 | 13/30 | 20/30 |
| v111 / 128 / 29 | 31.24% | 4/30 | 4/30 | 1/30 | 4/30 | 13/30 | 19/30 |

“same24” means at least 24 consecutive equal pitches. Persistent cycle is a period2–8 pitch pattern repeated for at least24attacks; it can overlap same24 and is a diagnostic, not a universal ban on motifs. Bound means at least one generated MIDI0/127 attack. Every arm/horizon has30cases and zero UNKNOWN stops. Source32 reference: 0/30 same24, 0/30 persistent cycles, 0/30 bound cases. Only32has a complete guaranteed source reference;96is a separate stress horizon. Do not compare these counts to the older two-work96roster as an improvement claim.

Frozen training timing vocabulary is unchanged. 31/1927 source durations and8/1927 waits map to UNKNOWN; all rows remain in metrics, no rounding, filtering, new labels or training. Duration/wait/joint scores and summed head NLL therefore include explicit UNKNOWN targets. Source pitch accuracy measures agreement with one written continuation, not all musically valid possibilities or aesthetic quality. Written score timing is not expressive performance.

## Decision and next research gate

Fresh results confirm self-fed repetition and register drift remain. Larger width is not a reliable cure: seed29 width128 still cycles in13/30 stress cases. Source top1 near30% does not certify musical phrase development. No checkpoint promotion.

Reserve these six works permanently from training; after this first evaluation they are a **regression set**, no longer untouched evidence. Further model-development choices must acknowledge reuse. Next candidate experiment should learn longer-range phrase development with a matched control and held-out collection/composer grouping; labels must be justified from source notation or human judgments. Do not invent harmonic/phrase-quality labels, retrieve source phrases as new compositions, or silently add corrective output rules. Any new training data should be separate from this reserved set and audited before training. Do not repeat blind extra epochs as if failure were solved.

Verification: 443 unit tests passed; saved-weight cold replay results are recorded separately in `reports/fresh-heldout-v112-model-verification.json`. No Mac end-to-end latency certification was performed. Studio remains unchanged.
