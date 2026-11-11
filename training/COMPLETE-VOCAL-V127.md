# v127: a verified complete vocal line with genuine repeated-note exits

SOURCE ONLY: no models loaded, optimizer updates or production changes. This is168candidate next-note positions from **one** complete vocal line, not168new pieces or demonstrated musical improvement.

## Source and preserved performance

Purcell, *What power art thou* (Cold Song from *King Arthur*, Z628), named `voice` variable, Public Domain edition declaration, pinned Mutopia revision `2144afd6f52d56c5b6995b8b589ef1268b3139f0`. Raw source bytes and header are preserved, including arranger and source attribution. Official `convert-ly` output is separate. The domain is accompanied bass vocal melody, not certified unaccompanied instrumental writing.

Original complete score, compiler-unfolded complete score and whole named-voice isolation each have baseline/observer MIDI identity proofs. Isolation preserves the parallel original global timing Voice, without editing the melody or inventing meter/key/returns. The named whole voice matches the original full-score notation signature uniquely, including all note/rest/skip/tie onsets, durations, pitch, meter and bar phase. Its isolated MIDI attacks also match one complete original-score MIDI track **exactly in onset, duration and pitch** (track1,169attacks). Full original accompaniment remains in evidence but is not admitted as melody training targets. No highest-pitch choice, fragment cropping, omission of long rests or guessed return order is used.

One observed source clock reset is preserved, rather than silently smoothing it. There are no resolved ties to merge in this line. Original end rests remain in notation/MIDI; no ENDlabels are invented.

## Actual coverage, with and without intervening rests

The existing observed-attack run definition ignores intervening silence, while the model still receives every rest. These overlapping source-position counts must not be confused with uninterrupted audible runs:

| At least this many equal observed attacks | Actual next repeats | Actual next exits |
| --- | ---: | ---: |
| 2 | 87 | 38 |
| 3 | 52 | 35 |
| 4 | 24 | 28 |
| 8 | 2 | 4 |
| 16 | 0 | 0 |

The four>=8exit witnesses are at candidate indices13,58,66,103. Only13and66have8uninterrupted equal attacks: MIDI50→51 and58→57, each after eight real eighth notes. The other two contain intervening real rests; their uninterrupted tails are5and6attacks. Both actual continued-repeat witnesses also contain rests. Every context and genuine next target is preserved; none is relabeled to force a turn.

If later admitted to TRAIN, these examples would fill the previous **zero examples** for this long-tail exit statistic; they do not show that a trained model will learn or generalize it. The two uninterrupted exits are semitone changes, not evidence of broad phrase development or a remedy for excessive stepwise prediction. One composition's correlated windows must not be sold as cross-style coverage.

## Full-work quarantine and collection grouping

The predeclared second candidate, Purcell *Fairest Isle*, remains wholly quarantined (zero candidate rows). The complete original soprano Voice includes one global72quarter skip at onset0; the isolated melody with a separate timing Voice lacks this overlapping event, so strict full signatures disagree. Ignoring skips yields an exact musical-event match, but this diagnostic observation was **not** used to relax admission, delete the global skip or crop a convenient segment. It is a timing-layer representation issue, not a claim that the source music is defective.

Both editions are grouped as `PurcellH:Z628:complete-opera-all-editions`, covering the whole opera family for future split decisions; they are not two independent source collections. The quarantined sibling must not appear under an alternate title/split. Schubert Lieder (including consideration of D328), Telemann canons, Mozart Tomasi Lieder and the entire Boismortier Op40 family remain excluded from this TRAIN-candidate batch. No reserved source was admitted.

Other preliminary leads were not turned into training fragments: Allegri's chant uses explicit free-time `cadenzaOn`, unsupported by the current ordinary-meter codec; orchestral/piano repeated accompaniment is not silently relabeled a melody. An attempted broad text scan of a partial public repository was stopped to avoid fetching its whole blob corpus; lexical repetition was never treated as musical admission evidence. Candidate specifications were fixed before compilation, not chosen from neural evaluation scores.

## Future training constraints and verification

Candidate targets use no unknown duration classes versus v125, but have two wait labels absent there:5and8quarters, one position each. A later matched trial must derive these from TRAIN and expand both arms identically, retaining real silence. They must not be trimmed, capped or mapped to UNKNOWN. No new schedule, model choice or validation-based checkpoint selection has occurred here.

Independent verification repeats both official conversions, checks6baseline/observer MIDI pairs including the quarantined source, independently recompiles the complete admitted voice, reconstructs all168rows and exact tie/clock evidence, verifies the whole-score MIDItrack match and source disjointness. It records all long-tail source witnesses, including uninterrupted-tail counts.478unit tests pass. Full compiler inputs, logs, event exports and MIDI are losslessly archived; admission/report hashes bind them to the candidate data. Existing source files, model weights, checkpoints and Studio are unchanged.

The next gate is a frozen matched experiment with ordinary-source retention, both original v106parents, identical timing vocabulary and raw decoding, and all fixed checkpoints/seeds reported. Passing source checks is not a repetition cure, musicality approval, commercial-model clearance or minimum-MacBook latency certification.
