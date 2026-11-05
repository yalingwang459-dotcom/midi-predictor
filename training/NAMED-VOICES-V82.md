# Named voice audit v82: Giuliani Op.38

The theme and six variations explicitly name upperVoice/lowerVoice, and five
also name middleVoice. A read-only LilyPond observer now exports all 19 named
voice instances with exact rational main/grace clocks, rests, chords and ties.
Anonymous setup contexts contain no notes and are excluded only after checking.
Each score's exported voice identities must match its source declarations in order.
Converted file hashes must match v81, and all seven observed MIDI files must match
all original MIDI messages, tracks and tick resolution, including timing.

| Upper voice | Note events including grace | Chord onsets |
| --- | ---: | ---: |
| Theme | 106 | 0 |
| Variation I | 128 | 0 |
| Variation II | 187 | 0 |
| Variation III | 200 | 1 |
| Variation IV | 162 | 0 |
| Variation V | 246 | 0 |
| Variation VI | 332 | 4 |

None of these upper voices has overlapping successive principal onset groups.
This is not the same as complete monophony: variations III/VI have chords.
Do not flatten these chords into arbitrarily ordered next-note labels. Even the
other five structurally monophonic upper voices still need melodic-function and
form review. Source voice identity alone does not establish melodic importance,
exact phrase/variation alignment, resolved performed ties, or musicality.

`named-voices-quarantined.json` preserves all exported events; the audit report
summarizes structural findings. The source edition remains CC BY-SA 3.0 and the
whole Op.38 family remains one canonical work. No training admission, new weights,
installer or Studio changes. Beethoven families remain pending voice/form review.

Run with the research Python environment:

```
python scripts/audit-named-voices-v82.py --out /fresh/output --baseline /v81/output/giuliani-op38
```

Validation: source/conversion hashes, 19 explicit voice identities, seven complete
MIDI message comparisons, and six notation-export tests passed. Successful data
checks are not a claim that musical quality improved.
