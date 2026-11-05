# Explicit spacing and multimeasure-rest export v90

The notation observer now optionally listens to LilyPond skip-event and
multi-measure-rest-event. Existing exporter calls retain the original behavior.
The parser validates positive exact rational durations for the new event kinds.
Section boundary checks now also cover these written time spans. Nothing fills
a gap from estimated timing or relabels a skip as an ordinary audible rest.

Both CPE Wq132 and Bach BWV1006 Gigue were recompiled from the same verified
source and official-conversion hashes. All four MIDI outputs retain every message,
delta time, track and tick resolution. After removing the newly exported event
kinds, each complete event stream is exactly identical to the archived v88 stream.

Specific discoveries:

- CPE movement III has an explicit multimeasure-rest duration of 3/2 quarters at
  main clock 138. Exporting it resolves the previously rejected gap.
- BWV1006 Gigue explicitly writes two half-quarter skips at 48 and 193/2 quarters.
  They are preserved as skip tokens, including the trailing skip in source traces.
- CPE movement I has a 3/2-quarter multimeasure rest at 135, but also four skips
  used to place turn ornaments in parallel with a sustained note. The monophonic
  sequential codec still rejects the whole movement instead of treating these
  overlapping layout skips as silence or deleting them. Source events stay intact.
- CPE movement II needs no new spacing event and retains its existing attacks.

The extended codec preserves `skip`, `rest`, and `multirest` as distinct roles.
Only note/grace roles are next-attack targets. Intervening future timing tokens
are target annotations, never prematurely observed input. Full multimeasure-rest
durations advance the main clock exactly; no repeated notes are synthesized.

Affected v89 rows are REPLACED, not added to a duplicate corpus. The resulting
review archive contains 5947 distinct source target positions (50 grace targets)
across six canonical work groups: Quantz Minuetto/Capricio, Giuliani Op.38, CPE
Wq132/H562, JS Bach BWV1005 and BWV1006 family. Of v89's rows, 693 were replaced by
1673 regenerated rows, a net increase of 980. This is a small mostly Baroque
collection, not a cross-style musicality benchmark. The archive remains quarantine,
not runtime data or a commercially cleared training set.

Validation: four new tests include a real compiled fixture with ordinary rest,
skip and an eight-quarter multimeasure rest; its MIDI remains unchanged and its
next-attack context excludes future spacing. Other cases reject nonpositive
spacing durations and overlapping ornament-position skips. All 370 Python tests
passed. Separate archive checks verify SHA256, exact input-field allowlist,
unique source targets and whole-work split groups. No optimizer updates, weights,
installed Studio changes or installer.

Reproduce in research Python:

```
python scripts/export-spacing-events-v90.py --out /fresh/output --baseline /v88/output
```

The codec is still a representation experiment. A subsequent small learning
comparison should start from scratch, keep whole works together, and report
source-next fit and self-feedback failures separately from listener musicality.
Neither a growing sample count nor passing tests establishes music quality.
