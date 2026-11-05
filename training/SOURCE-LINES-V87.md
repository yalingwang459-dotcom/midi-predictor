# Exact source next-event records v87 — review quarantine

This step moves from local resemblance diagnostics to actual observed-next-event
records. It does NOT manufacture a compositional rule from octave alternation.
Eighteen source lines were checked: the 11 explicitly solo Quantz flute scores,
and seven explicitly named Giuliani upper voices. Beethoven compiler voice
fragments remain excluded because they are not persistent annotated melody lines.

Nine whole lines pass the conservative structural gate, yielding 1564 unique
source target positions. They belong to TWO canonical works, not nine independent
compositions. Each row contains at most 64 observed prior events, the actual next
source event and exact rational rest duration. Both work identity and split group
are retained. No target/future events enter the observed input, no velocity/key/
harmony/phrase labels are invented, and the source written repeat clock remains
intact. All rows still explicitly say training_admitted=false.

A whole line is rejected for chords, overlaps, unresolved grace notes or ties,
noninteger pitch, timing not exactly representable at 24 ticks per quarter,
duration outside the current 1–96 tick runtime range, or rests beyond its 48-tick
limit. Nothing is rounded, shortened, pitch-ranked, cropped, or repaired. This is
a compatibility gate, NOT a music-quality gate: excluded ornate/polyphonic music
is not bad music. Restricting training permanently to this subset would bias the
corpus toward simpler notation, so it is only a review-stage feasibility archive.
Giuliani upperVoice identity still does not certify melodic function everywhere.

The review archive is `training/research-archives/source-lines-v87/review-records.jsonl.gz`.
Its deterministic gzip round trip and uncompressed SHA256 are checked. The source
hashes and per-line rejection reasons are recorded in
`training/reports/source-lines-v87-audit.json`. Source editions remain separately
attributed CC BY-SA 3.0 candidates, with no commercial-model clearance asserted.

Reproduce using research Python:

```
python scripts/prepare-source-lines-v87.py
```

Four new tests cover exact source targets, 64-note context, no repair of rejected
lines, no timing rounding/rest clipping, and isolation of observed inputs from
changed future notes. Independent archive verification checks unique source
positions, whole-work grouping, strict past-only context and hashes. No train/test
split has been made: dividing variations of either work into both splits would
leak the same composition. Two works are insufficient for a useful general
musicality result, so no optimizer updates or promoted weights are produced.
No installed Studio changes or installer.
