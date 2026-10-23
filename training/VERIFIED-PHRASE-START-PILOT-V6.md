# Explicit phrase-start verification pilot — 2026-10-23

Completed source and timing checks for the two explicit-phrase candidates. No model
training or desktop changes. Source revision1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35.

Both MusicXML files explicitly carry copyright metadata `OpenScore (CC0)`. This resolves
the missing score attribution in their analysis headers without assuming that every
file in the corpus has the same license. Original Mark Gotham analysis remains
CC BY-SA4.0, separately from the CC0scores. Preserve attribution as documented in
`reports/HUMAN-HARMONY-ATTRIBUTION.md`; no score files or new weights are redistributed.

Both scores pass the existing full harmonic measure/time/meter alignment audit.
Explicit `Form: ... Phrase ...` headings anchor to the next ordinary numbered source
measure (including copied ranges), not to an inferred double bar or a lyric heuristic.
Alternative-reading anchors require manual review. Section/Verse headings do not
become phrase starts. Labels describe starts only; no phrase-end targets, terminal
cadence classes or negative/non-boundary labels are fabricated.

| Work | Explicit phrase starts | Vocal role |
| --- | --- | --- |
|Schubert, *Der Doppelgänger*, D.957/13|m5,m15,m25,m34,m43|one named Voice part|
|Coleridge-Taylor, *Oh, the Summer*|m3,m11,m19,m27|Soprano and Contralto; no automatic melody choice|

The9source starts are expanded to absolute quarter-note offsets in
`reports/verified-phrase-start-pilot-v6.json`, with score/analysis hashes, source rights,
analyst attribution and limitations. This is timing/provenance verification, not an
independent judgement that the analyst's full phrase analysis is complete or uniquely
correct. Unlabelled regions stay unknown. These2works are not added to the existing
train/test splits, so previous evaluations remain traceable.

```sh
python scripts/verify-phrase-candidates.py /tmp/when-in-rome-corpus training/reports/verified-phrase-start-pilot-v6.json
```

Decision: preserve this as an explicit-start pilot, not a trainable phrase corpus. Nine
starts across2works cannot establish learned phrase structure, and one work needs
vocal-role review. Collecting many more independently verified boundaries and typed
cadences remains necessary. A future predictor must infer phrase state from past
notes; these future starts can be supervision outputs, never supplied as known future
input. Do not train a classifier by treating the rest of every score as negative.
