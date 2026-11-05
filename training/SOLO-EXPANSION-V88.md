# Independent unaccompanied source expansion v88

Seven source files representing SIX new canonical work groups were archived from
Mutopia revision 2144afd6f52d56c5b6995b8b589ef1268b3139f0:

| Work group | Material inspected | Current structural result |
| --- | --- | --- |
| C.P.E. Bach Wq132 / H562 | Three solo-flute sonata movements | Grace-note representation unresolved |
| J.S. Bach BWV1001 | Presto | Chords and multiple compiler voice contexts |
| J.S. Bach BWV1003 | Allegro | Chord attacks/overlaps |
| J.S. Bach BWV1005 | Allegro assai | 1196 notes, 1195 next-event records |
| J.S. Bach BWV1006 family | Preludio and Gigue | Preludio has chords/multiple contexts; Gigue yields 332 records |
| Quantz Capricio | Solo flute | Grace-note representation unresolved |

The two BWV1006 movements are ONE group, including the related BWV1006a
transcriptions; all movements/editions/transpositions must stay on one side of a
split. BWV1013 remains reserved and was not added. Compiling an unaccompanied
violin score does not make it monophonic: all principal chords remain archived.
Tiny temporary compiler voice fragments are NOT accepted as standalone melodies.
A conservative score-level gate rejects all note streams when their number does
not match the number of separately compiled MIDI scores. This gate is a necessary
safety check here, not a generic proof of persistent voice identity.

All sources officially converted and compiled successfully; a second compilation
with the read-only exact-notation observer preserves every MIDI message, delta
time, track and tick resolution in nine outputs. Original/converted hashes,
edition licenses, complete source headers and per-stream rejection reasons are
recorded. CPE's edition is CC BY-SA 2.5, the violin editions and Quantz source are
CC BY-SA 3.0; none is silently called Public Domain or commercially cleared data.

New review archive: 1527 source-next records from TWO work groups. Together with
v87's 1564 records, there are 3091 review records across FOUR eligible canonical
groups. This remains a small, Baroque-heavy collection. Only the newly eligible
sources are J.S. Bach; adding a CPE/Quantz source candidate does not mean the
current model has learned those composers. No training/test split or statistical
music-quality claim follows. The whole current format rejects rather than crops
ornate, chordal, tied, ambiguous or off-grid lines. Fixing ornament representation
is needed to avoid systematically discarding richer notation.

These are written note targets, not certified performed sound: trill signs and
other expressive notation remain in the exact event archive and are not realized
as invented note attacks. No velocity, harmonic or phrase annotations are made.

Reproduce with the research Python environment:

```
python scripts/expand-solo-sources-v88.py --repo /path/to/pinned/MutopiaProject --out /fresh/output
```

The deterministic gzip archive round trip and SHA256 are checked. Ten focused
notation-export/admission tests passed; independent archive checks verify source
work groups, unique target positions and strict past-only context. The expanded
source files, manifests and exact events remain quarantined, as do the records.
No optimizer updates, new weights, installed Studio changes or installer.
