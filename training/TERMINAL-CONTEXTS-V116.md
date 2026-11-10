# Corrected source endings and near-end continuation audit v116

## Correction to v115

The original endpoint gate checked a final `|.` at the end of complete music-clock notation, but failed to inspect written return instructions outside exported note/bar events. KoppraschOp6study29 ends its printed music with `Da Capo al Fine.`: return to the beginning and stop at Fine. That printed last note is **not a verified performance ending**. One of the24v115positive ENDlabels is therefore unreliable. Previous “24verified whole-score endings” wording was too strong. Historical manifests, label-based metrics, optimizer checkpoints and rejected models are preserved unchanged; the current26endpoint pool excludes the **entire study29** from END/CONTINUEsupervision until form order is resolved, without fabricating a replacement target. Original note TRAINarchives are not deleted or silently relabeled. No installed Studio used these experimental ENDweights.

This discovery does not establish that one questionable label caused all previous repetition/false-stop failures. Study40's genuine12repeat ending remains verified; the missing-ENDrepresentation observation survives, while v115positive-label reliability is corrected.

## Concrete data prepared

- Start from the24v115horn endpoint candidates, exclude study29, retain23. Add three previously verified whole TRAINlines: BachBWV1005Allegro, QuantzCapricio and PlayfordDivisionViolin04's explicitly named violin role. Final26endpoints across four source families/composer domains, not26independent styles. Playford is a melody over a ground bass; Quantz is a named flute line. Do not claim the entire pool is certified standalone solo repertoire.
- Preserve every actual-next-attack context once, plus exactly one ENDcontext per admitted complete line: **11278positions =11252CONTINUE+26END**. Selected-pool natural ENDfrequency is **0.2305%**. This describes these sources, not all music or every user request.
- Flag the last32actual-next-attack positions per line: **832near-end CONTINUEexamples**. These retain actual next attacks and often look cadence-like; they are not invented negative melodies or a quality label. Distance-to-terminal and the near-end flag are audit metadata only, not model input. Each9feature input contains only already-observed notes/silence and causal timing/register state.
- Notes in these four families were already in parent TRAIN; the three additional ENDcontexts are newly annotated terminal supervision, not fresh melody validation. New group metadata conservatively links Quantz to the same Gieddes anthology and Playford to the same1685collection. Existing v112reserved works and all old validation groups remain excluded. No optimizer uses this pool yet.

Original score source hashes and note archives are checked against prior source audits; all11252continuation prefixes and target indices exactly match existing TRAINrows. Added three complete sources were independently converted to historical2.24.3target syntax (byte-identical to archived converted hashes), then compiled with current LilyPond2.25.12both with and without the notation observer. All four MIDIpairs match message-for-message, including Playford's separate ground-bass score; exported original source notes, rests, timing and bar metadata match archived events. Compiler evidence is archived.

## Three new source-only candidates retained

BachBWV1013complete flute-partita source, QuantzAllegro and DevienneOp70Sonata2Rondeau were fetched from the pinned Mutopia revision with source/license declarations preserved. **Zero rows admitted**: no guessed ending from their file boundaries. BWV1013/Allegro require whole-movement/repeat/finalbar semantics and compiler verification under the endpoint gate. Devienne explicitly contains Fine/DaCapo instructions, requiring performance-order interpretation. The alternate saxophone edition of BWV1013must stay with the same canonicalwork if later used. Sources remain quarantined, not new validation or new training data. The directive scan is a conservative warning mechanism, not a complete musical-form parser; an isolated segno can denote an entrance rather than a return and needs context review.

## Frozen v115 model error audit on corrected natural-frequency pool

All four fixed existing cores, unchanged ENDargmax and weights, all11278positions. No loss/threshold/seed selection, new model training or runtime repair.

| Seed/arm | ENDrecognized | False END on real CONTINUE | False END near ending | Precision among predicted END |
|---|---:|---:|---:|---:|
| 17/control | 0/26 | 0/11252 | 0/832 | — |
| 17/learned_end | 24/26 | 1225/11252 | 110/832 | 1.92% |
| 29/control | 0/26 | 0/11252 | 0/832 | — |
| 29/learned_end | 24/26 | 1321/11252 | 147/832 | 1.78% |

Both learned models recognize24/26endpoints:23were already ENDtraining positives; each recognizes only one of the three newly annotated endings, in different works. This is a TRAIN-source error audit, not independent endpoint generalization. The10.89–11.74%CONTINUEfalse-ENDrates and1.78–1.92%ENDprecision expose a large tradeoff hidden by high training-ending recall. Positive/negative loss balancing in v115does not represent this0.2305%natural class prevalence. That mismatch is documented, **not proven the sole cause**, and no inference prior correction or tuned threshold has been applied.

Near-end false-ENDcounts110/832and147/832are reported separately from10420farther continuation positions. All source/model outputs are retained, including controls that never stop and recognize no ending. Counts from overlapping contexts within26works/fourfamilies are correlated; no aesthetic-quality or commercial-model clearance follows.

## Verification and next gate

455unit tests pass. Independent verification reconstructs all11278labels/contexts and832near-ending negatives from source-position links, checks excluded study29and reserved groups, repeats three complete-score compilations/fourMIDIidentity pairs, and cold-replays48single-prefix ENDdecisions across all four source groups/models; probabilities agree with batched scoring within1e-6. All four model hashes remain unchanged. Compiler logs/TSV/MIDI, dependency information and deterministic source-record archive are preserved. An early annotation-only pass retained the same26endpoints but had two stale prose counts; both reports are archived and identical records/all model results are verified after correcting that text.

No new optimization, installed model update or installer. Next trial design should compare corrected diverse endpoints with representative continuation contexts and an explicitly declared class-prevalence objective, preserving group splits, both seeds, false-stop rates and useful completion coverage. Before using any new score as an independent validation group, finish its whole-source/form/voice/clock and edition-rights audit; do not turn the quarantined candidates into favorable test examples. Endpoint learning remains a diagnostic side task: it must not substitute for musical next-note progression or label fewer emitted notes as better composition.
