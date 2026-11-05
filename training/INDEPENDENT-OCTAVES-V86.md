# Independent-work check v86: negative transfer result

The unchanged v85 exact octave/subdivision relation checker was applied to both
archived Beethoven works, Op.76 and WoO78. The direction was fixed before running:
every lower-staff compiler voice context against every upper-staff context.
Every pair and its nonmatches is retained; no best pair, transposition search,
time shift, source reduction, note insertion or retiming was selected afterward.

| Work | Compiler voice streams | Cross-staff pairs | Pairs with any local match | Subdivided matches |
| --- | ---: | ---: | ---: | ---: |
| Op.76 | 18 | 65 | 6 | 0 |
| WoO78 | 39 | 338 | 4 | 0 |

The matches are single-attack equal-pitch/octave covers, NOT the multiple-attacks
per reference span witnessed in Giuliani variation V. Pair denominators overlap;
counts must not be pooled as independent training examples. Empty contexts and
nonmatching fragments remain visible. Different compiler streams may represent
temporary polyphonic contexts, not persistent compositional voices.

Conclusion: the precise v85 subdivision relation has NOT been demonstrated on
these independent works under this cross-staff scope. Do not promote it as a
general composition rule or a justified general auxiliary objective. This does
not prove that Beethoven lacks octave elaboration: this checker does not compare
successive variations, resolve changing melodic roles, or search structural time
correspondences. The negative result is scoped to the fixed measurement.

Source protection checks: original SHA256 and official conversion hashes match
v81; parent staff identities are explicitly up/down; all note/rest/chord/grace/tie
export events remain archived, and each compiled MIDI matches every original
message, delta time, track and tick resolution. Neither source is flattened into
a monophonic melody or admitted as a next-note training sequence. Edition license
is Public Domain as declared in each source header, distinct from Giuliani's
CC BY-SA edition.

Artifacts: per-work `staff-events-quarantined.json` and the full comparison report
`training/reports/independent-octaves-v86-audit.json`. Reproduce using research Python:

```
python scripts/audit-independent-octaves-v86.py --out /fresh/output --baseline /v81/output
```

Eleven focused exporter/relation tests passed. The checker itself is unchanged
and its SHA256 is recorded. No new optimizer updates, weights, music-quality
claims, source admission or installed Studio changes.

Research decision: stop treating hand-identified octave patterns as a proposed
universal learning target. They remain descriptive diagnostics. Any subsequent
training comparison should learn source next events from causally observed
context, with whole-work validation and source-resemblance/listening review;
these polyphonic sources still require defensible voice/function data before
admission. This experiment does not solve melodic development or musicality.
