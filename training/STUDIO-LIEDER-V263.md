# v263 — CC0 score catalogue and conservative vocal melody preflight

No model was loaded, trained, installed or promoted. This stage changes the research direction from repeated small objective/feature adjustments to source preparation. It does not resolve same-pitch collapse or certify musicality.

Pinned OpenScore/Lieder commit: `38c5db510224d9facdc4b08d741fc788cfb58ea8`. The project declares CC0-1.0; metadata and 19 selected source score files are preserved in the evidence archive. This declaration does not relicense prior weights or establish worldwide clearance for all underlying compositions. Human harmonic analyses and lyrics are not training targets.

The UTF-8, NUL-delimited catalogue contains 1,462 MXL files and 127 composer names. All composer surnames from every status in the previous human-harmony inventory, plus protected/current source families, are excluded conservatively. Remaining composer families are deterministically partitioned into candidate training and reserved groups. These are new-catalogue partitions, not globally fresh or composer-unseen certification. Global work/alias/content deduplication is still required.

Before score-note parsing, the pilot roster was frozen by hash: 12 candidate composers, up to two collection groups each, 19 files total. Failures remain on the roster, with no replacements. Only candidate training score bodies were fetched. Eleven files meet the strict explicit single lyric-bearing vocal part contract. They are accompanied song melodies, not unaccompanied instrumental gold.

Only two within-measure five-note windows were confirmed: one continued repeat and one actual exit after four repeated pitches, both in 6/8. This is a conservative lower bound, not a count of complete-song repetitions. No cross-bar joining, tie-chain reconstruction, grace skipping, polyphonic flattening, or navigation expansion is performed. All overlapping chord members including the first head are excluded. Therefore these files are **not admitted to MIDI model training**.

Verification covers synthetic actual exit/continue, rest/gap/tie/grace/chord/navigation boundaries, archive hashes and Git blob identities, composer-family partition separation, and reproduction of both witnesses from archived score bodies. Reusing the extraction function checks reproducibility, not independent validation of every original score. Full source timing, concert pitch/transposition, attack/tie/traversal semantics, runtime codec alignment and global lineage/dedup remain unresolved.

An initial tree listing used Git `ls-tree -l`, which triggers unwanted lazy retrieval of object sizes in a partial clone. It was stopped before score extraction or protocol freezing and replaced with an object-ID/path-only listing. Catalogue byte sizes remain null; source SHA256 and Git blob identities are checked for the actual pilot files. No evidence was selected based on model output.

Next admissible stage: certify full melody event extraction on this fixed pilot, including cross-bar continuity and transposition, then reassess usable repeated-note exit/continue coverage. Expand only under a newly frozen roster if needed. Do not train on unresolved extraction, treat these two witnesses as sufficient, or update Studio based on this catalogue.
