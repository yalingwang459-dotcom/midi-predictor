# Independent variation sources v81 — admission pending

Three further canonical works have been archived from immutable Mutopia revision
2144afd6f52d56c5b6995b8b589ef1268b3139f0:

| Canonical work | Source edition declaration | Variations | Compiled note attacks |
| --- | --- | --- | --- |
| Beethoven Op.76 | Public Domain | 6 | 3177 |
| Beethoven WoO78 | Public Domain | 7 | 3215 |
| Giuliani Op.38 | CC BY-SA 3.0, Glen Larsen | 6 | 1707 |

These are three works, not 22 independent theme/variation examples. Combined with
Quantz, there are four candidate families by three composers. This is still a small
classical collection; it does not establish cross-style coverage. Beethoven piano
and Giuliani guitar sources are polyphonic, unlike the earlier monophonic flute
candidate. They must not be flattened, reduced by highest-note selection, or fed
into the existing monophonic next-event model without a justified voice audit.
All editions/transpositions/variations of each canonical work remain one split.
No split is assigned and none of these new works is admitted for training yet.

The script archives all local include dependencies, retains original license and
attribution headers, uses official convert-ly (inheriting the entry file version for
unversioned includes), compiles all three families and inventories MIDI attacks.
Ten source files produced nine MIDI outputs. Original and converted SHA256 values
are recorded. A successful compile verifies parsing, not melody extraction,
formal alignment, performance fidelity or musicality. Simultaneous MIDI attacks
are reported explicitly. Source scores include variation labels, but exact temporal
boundaries/voice roles have not been exported as verified supervision.

Reproduce with the research Python environment and a pinned Mutopia clone:

```
python scripts/curate-variation-sources-v81.py --source-repo /path/to/MutopiaProject --out /fresh/output
```

The source folder contains preserved editions and per-work candidate manifests;
`training/reports/variation-sources-v81-audit.json` inventories compilation results.
Converted files, compiler logs and MIDI stay under ignored research runs. Source
hashes, positive simultaneous-attack flags, successful compile returns and
non-admission flags were independently checked after compilation. No optimizer
updates, new weights, listening claims, commercial model clearance or Studio
changes are included in this step.

Next admission work: observe named voices and source variation boundaries in
these scores, preserve chords/ornaments/repeats, and establish which voice is a
usable melodic line without a pitch-ranking heuristic. Reject ambiguous passages
rather than inventing melody labels. Only after coverage and held-out-work design
are sufficient should a fixed-budget causal-model comparison start.
