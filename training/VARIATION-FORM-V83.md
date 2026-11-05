# Giuliani written form audit v83

Explicit upperVoice repeat bodies are now measured by LilyPond at their source
start/end, with a read-only applyContext callback. The source scanner locates
only named-variable volta blocks, masks strings and nested LilyPond comments,
respects nested music braces, and rejects ambiguous/nested repeat structures.
It does not parse pitches or assign harmonic functions. Source-line locations in
the report refer to the officially converted files used for this audit.

All seven scores contain two repeat bodies, giving 14 written sections. A
one-quarter pickup is preserved inside the first body. Main-clock coordinates
are quarters from the source music start, not bar counts or unfolded MIDI time.

| Role | First body | Second body | Following unrepeated tail |
| --- | --- | --- | --- |
| Theme | 0–32 | 32–64 | 0 |
| Variation I | 0–32 | 32–64 | 0 |
| Variation II | 0–32 | 32–64 | 0 |
| Variation III | 0–32 | 32–64 | 0 |
| Variation IV | 0–32 | 32–65 | 0 |
| Variation V | 0–32 | 32–64 | 0 |
| Variation VI | 0–32 | 32–64 | 36 quarters |

Variation IV's 33-quarter second body is what the archived score compiles;
it is not corrected, rescaled or declared a compositional requirement. It needs
edition-level review before any beat-aligned relation is admitted. Variation VI's
36-quarter tail remains separate, rather than being forced against the theme's
second body. Equal-length sections elsewhere still do not establish exact
motif/phrase/note correspondence. These are written repeat bodies, not a claim
that every MIDI repeat has been unfolded twice.

Checks: every source/conversion hash matches v81; callback context is explicitly
upperVoice; all callbacks have zero grace offset; layout/performance callbacks
agree on each boundary; sections are contiguous and positive; upper-voice ends
from v82 cover the repeated sections and measured tails. All seven MIDI files
preserve every original message, delta time, track and tick resolution. Ten
focused tests passed, including a real LilyPond notation fixture and source scanner
edge cases. Source JSON retains license and canonical-work grouping.

Reproduce in the research Python environment:

```
python scripts/audit-variation-form-v83.py --out /fresh/output --baseline /v81/output/giuliani-op38
```

No optimizer updates, new weights, listening results, user Studio changes or
training admission. This audit resolves section boundaries; melody function and
musically justified relation targets remain unverified. Beethoven sources still
need their own audit. Compilation/tests do not imply musical quality improved.
