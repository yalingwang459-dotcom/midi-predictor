# Causal written-grace codec v89 — representation prototype, no training

Grace attacks now have their own role, pitch and exact written duration rather
than being deleted, forced into principal onset slots, or assigned a fictitious
performed duration. Principal notes and explicit rests advance the main clock;
grace notes do not. Source main/grace clocks remain audit traces, not model input.
Each prediction row has exactly one next attack (principal or grace) as its target.
Future intervening explicit rests are target annotations, not input. Input ends
at the preceding observed attack and contains at most 64 written events.

Important leakage correction: LilyPond's negative grace offsets reflect the total
length of the entire grace group, including later grace durations. Passing those
offsets into a causal predictor would leak future information. The codec's input
allowlist is ONLY `role`, `pitch`, `written_duration_quarters`. No absolute main
onset, negative grace offset, bar phase, group total or future-rest information is
fed in. A test changes a later grace duration (and hence earlier exported negative
offsets); the earlier observed features remain identical. Original raw offsets
are retained unchanged in source archives for verification.

Twenty-four lines were checked. Nineteen pass this stricter written-stream gate,
yielding 4967 distinct source target positions including 47 grace targets across
FIVE canonical works: Quantz Minuetto, Giuliani Op.38, CPE Wq132/H562, Quantz
Capricio and JS Bach BWV1005. These records REPLACE overlapping source examples
from v87/v88 in this representation experiment; never add the counts together.
All variants/movements/editions/transpositions keep the same whole-work group.
Only the CPE second movement passes; the other movements remain quarantined.

This codec also found main-clock holes in some event exports: CPE movements 1/3
and Bach BWV1006 Gigue, including explicit source skips not exported by the
previous note/rest listener. It rejects those whole lines instead of inventing
rests or pretending the notes are contiguous. Earlier review archives remain
preserved, never promoted training data. A future skip/multimeasure-rest exporter
must verify these events from the actual score before resolving the exclusions.
Giuliani variations III/VI remain rejected due to simultaneous/chord events.

This is not an optimizer-ready replacement for the existing 24-tick, velocity/
meter-aware runtime. No velocity, phrasing, harmonic functions or performed grace
allocation are fabricated. Full source timing/meter exists in the audit archive;
this prototype deliberately omits any feature whose causal availability is not
established. Trill/expressive signs are not realized as invented note attacks.
No claim of new musicality, appropriate ornament frequency or hardware latency.

Reproduce using research Python:

```
python scripts/prepare-grace-events-v89.py
```

Five new tests verify distinct grace roles, rational timing, future-grace-offset
isolation, future-rest isolation, one-attack targets, and whole-line rejection of
gaps/overlaps/chords/ties. Archive verification additionally checks deterministic
gzip round trip, SHA256, target uniqueness, source grouping and input allowlist.
The report is `training/reports/grace-events-v89-audit.json`; the review records
remain quarantined under `training/research-archives/grace-events-v89/`.
Source editions retain their separate CC BY-SA versions and attribution; no
commercial-model clearance is asserted. No optimizer updates, weights, installed
Studio changes or installer. A five-work representation sample is insufficient
to certify learned composition or generalization.
