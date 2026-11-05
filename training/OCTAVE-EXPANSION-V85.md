# Verified written octave/subdivision relationship, v85

The v84 interval matcher found almost no long exact relationship between the
Giuliani Op.38 theme upperVoice and variation V upperVoice. That does not imply
bad music or missing thematic content. A subsequent source inspection identified
a concrete within-score relationship between variation V's lowerVoice and
upperVoice, which this audit verifies exhaustively rather than by pitch ranking.

Of 124 principal lower-voice attacks:

- 116 are covered by two successive upper attacks of half the original duration,
  first at the lower pitch, then one octave above.
- 6 have the same timing but the second attack is two octaves above.
- 2 retain the original duration, one octave above the lower pitch.

All 246 upper principal attacks are accounted for exactly once, unchanged, in
original source order. No pitch folding, duration scaling, rounding, invented
attacks, chord selection or deletion is used to make the relation fit. The witness
records retain both original notes and exact rational clocks. This proves a
local notated octave/subdivision relation; it is NOT a verified mapping from the
theme into variation V, nor a claim that either named voice is the melody.

The same hypothesis was measured against all seven roles, with nonmatches
reported instead of forcing it to fit. This is a post-hoc descriptive analysis,
not a held-out statistical experiment or a learned model. It supports treating
pitch register, pitch-class relationships and rhythmic elaboration separately
when designing representation research. It does not justify an inference rule
requiring octave alternation, banning repeated notes, or copying source phrases.

The checker rejects gaps, overlaps, pitch-class mismatches, boundary-crossing
notes, chords, rests, ties and grace events within each reference span, rather
than deleting them to obtain a match. Sources remain intact. Its conservative
scope cannot explain all ornamentation, harmonic function or abstract variation.

Artifacts: `training/reports/octave-expansion-v85-audit.json` stores all 124
source witnesses and all-role totals. It verifies the input against the v84 input
hash. Reproduce with research Python:

```
python scripts/audit-octave-expansion-v85.py
```

Five dedicated tests exercise exact fractional timing, octave offsets, pitch-class
mismatch, non-covering/overlapping spans, chords, rests, ties and grace barriers.
No optimizer updates, model musicality claim, source admission, commercial model
clearance, new installer or installed Studio changes. One work remains one split.

Next model work needs multiple independent works with similarly justified
relations, plus a causal-only experiment: future notes may supply training labels,
but never inference context or a retrieved continuation. This one-work relation
alone does not justify another claim that training has solved musicality.
