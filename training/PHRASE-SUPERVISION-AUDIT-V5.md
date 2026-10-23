# Phrase/cadence supervision semantic audit — 2026-10-23

Data verification completed. No phrase model trained and no app weights changed.

## Finding

The49 time-aligned manually analysed scores contain61 standalone `||` tokens,
including6 immediately followed by a new key. The pinned source `syntax.md` explicitly
uses `||` for pivot chords. However, `Code/converters_local.py:retrieve_phrase`
converts the same token to a Phrase label. It also calls duration deduction and
initial-segment filling. Converted .dez files contain115Phrase segments, which are
not115independent, semantically verified human phrase-boundary judgements.
Copied measures and synthetic segment expansion mean raw marker and segment counts
need not match. A pivot chord can also coincide with a phrase boundary; the6instances
are ambiguity candidates, not proof of6wrong annotations.

None of the49aligned analyses has an explicit `Form: ... Phrase ...` heading or
`Cadence:` field. The wider179-file inventory has explicit phrase headings in two
works outside this aligned/approved subset: Schubert *Der Doppelgänger* and
Coleridge-Taylor *Oh, the Summer*. These cannot silently bypass source/alignment review.
Section labels like Verse/Intro are not automatically phrases. The chord symbol
Cad64 describes harmony, not a typed PAC/IAC/HCcadence label.

The lack of structured Cadence fields does not exclude discussion in free-text notes;
this audit does not claim those notes have been exhaustively musicologically reviewed.
No missing label is converted into a negative/non-boundary target.

## Artifact and reproducibility

`reports/phrase-supervision-audit-v5.json` records all per-work candidate locations,
analysis checksums, source revision and evidence-code checksums. Evidence is pinned to
When-in-Rome revision1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35. Adapted source headings
retain the attribution/license in `reports/HUMAN-HARMONY-ATTRIBUTION.md`.

```sh
python scripts/audit-phrase-supervision.py /tmp/when-in-rome-corpus training/reports/human-harmony-inventory.json training/reports/phrase-supervision-audit-v5.json
```

Tests distinguish repeat barlines from candidates, flag pivot-use ambiguity, preserve
untyped boundaries as untyped, and avoid treating verses/Cad64as phrase/cadence truth.

## Decision

Approved phrase and cadence-type training targets:0in this audit. Do not train on the
115converted segments under a claim of reliable human phrase supervision. The next
required work is independent score-license and alignment verification of the explicit
phrase candidates, followed by semantic review of boundaries and typed cadences.
When labels are eventually usable, they must remain training outputs; a live predictor
cannot receive a future phrase endpoint that the user has not supplied. Current
weights and previous empirical failure records remain unchanged. No download needed.
