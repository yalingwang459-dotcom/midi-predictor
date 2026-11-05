# Local variation witnesses v84 — descriptive evidence, not supervision

This audit compares Giuliani Op.38's upperVoice theme with each variation's
explicitly named voices within independently measured written repeat bodies.
It records exact local contiguous witnesses with original pitches, clocks and
source voice identities. Uniform transpositions are recognized through intervals;
no source notes are shifted. The primary comparison requires interval, preceding
and following duration, and intervening rest gap all identical. The secondary
interval-only comparison explicitly ignores rhythm. Neither comparison rescales
time or forces equal-length passages into a note alignment.

Concrete upperVoice findings (lengths below are transitions, one less than notes):

| Variation | First body: exact interval+rhythm / interval only | Second body |
| --- | --- | --- |
| I | 7 / 8 | 8 / 8 |
| II | 0 / 4 | 0 / 6 |
| III | 3 / 6 | 3 / 6 |
| IV | 2 / 7 | 4 / 7 |
| V | 1 / 1 | 1 / 1 |
| VI | 3 / 4 | 3 / 4 |

For example, I retains the theme's A4–G#4–F#4–E4–D#4–E4–F#4–G#4
with exact timing in its first body. II has local interval sequences in common
but none with exactly matching adjacent timing under this conservative comparison.
These witnesses are not proof of an intended compositional motif: common scales
can match. V's upperVoice source uses extensive low/high octave alternation;
low matches do not establish bad music or absence of a thematic relation.
All other named voices are compared separately without automatically declaring
the best matching one the melody. No inferred melodic-function label is emitted.

Matching runs break at chords, grace attacks and ties. Principal attacks at these
barriers are conservatively excluded from this particular matcher, not erased
from the archived source or training corpus. A note crossing a section boundary
is excluded rather than trimmed. Rests/skips between retained attacks remain as
explicit gap values. This deliberately incomplete view cannot assess ornamental,
harmonic or more abstract transformations, and cannot certify whole-piece novelty.

This work establishes a distinction useful for a future controlled experiment:
source material may retain exact local events, retain intervals while changing
rhythm, or develop in ways this matcher cannot explain. Automatically labeling
these categories as good/bad music or using a similarity threshold as ground truth
would be unjustified. No auxiliary training targets have yet been admitted.

Artifacts: `training/reports/variation-relations-v84-audit.json` records input
hashes and source-event witnesses; `scripts/audit-variation-relations-v84.py`
reproduces it. Four focused tests cover transposition vs changed rhythm, chords,
ties/graces, rest preservation and boundary non-trimming. No optimizer updates,
new weights, source-fragment retrieval output or installed Studio changes.
