# v161 — metadata-only explicit soloist source inventory

2026-11-13 (Asia/Shanghai). No predictor query, optimizer update, dataset admission or Studio change. This is the next source investigation, not another trained model.

The pinned existing Mutopia repository(revision2144afd6f52d56c5b6995b8b589ef1268b3139f0)contains Beethoven's RomanzeOp40andOp50for violin and orchestra. Both main score headers declare **Public Domain**, retaining the original typesetter declaration and source edition attribution. This inventory does not make a new legal/ML-rights determination. All20raw files(ten perwork, including full orchestra)are stored byte-for-byte with hashes under `source-candidates/principal-romances-v161`; no notes or copyright headers are trimmed.

The main score explicitly binds `violinoprincipale` to a named Staff, and that part's instrumentName says “Violino principale.” This is better role evidence than assuming VoiceAor the highest pitch is the melody. It is still only principal soloist evidence: these works have orchestral accompaniment, may contain chords and Solo/Tutti sections, and not every note is thereby certified as an independently complete lead melody. Do not train accompaniment staves or take top chord tones.

The metadata proposes a conservative joint collection group `BeethovenLv:Romances:Op40-Op50:all-arrangements`, but leaves its split **UNASSIGNED_CANDIDATE**. Exact normalized aliases have no matches in the checked v147active source metadata/v112reserved source metadata. Complete historical canonical/split/edition clearance remains pending; this is not a declaration that allpossible arrangements or prior private archives are cleared. Allprotected families stay untouched.

The cache does not contain the proposed Telemann solo Fantasias. Its Telemann canonic sonatas are evaluation-reserved, so they are not substituted as new training music. Quantz's cached Capricio was only inspected, not admitted or labeled as a new independent style.

Source readiness remains false. Next gates are official2.10.3version conversion with originals preserved, actual original-part played order and clock/tie/grace/chord verification, explicit soloist/Voice semantics and source-prefix targets, and independent full-score/isolated-part MIDIchecks. Both violin parts contain appoggiaturas, afterGrace and ties; do not bypass these issues by silently deleting ornaments or using played durations as mislabeled written targets. No phrase/cadence/ENDlabels are invented.

`inventory-principal-romances-v161.py`is idempotent and pins the source Gitrevision. The separate verifier re-reads everyraw file from that revision, checks all20bit-exact copies/hashes, bothPublicDomainheaders and principal-role header evidence. This verifies the inventory only; no compiler or model is invoked, and no claim is made that Beethoven's music has been learned.
