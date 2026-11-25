# v281 — Notochord pretrained baseline feasibility, not an evaluated model

Change of research direction after repeated scratch-model failures: review an existing real-time MIDI event model rather than add another unqualified fine-tune. **Zero model inference, optimizer updates, weight downloads, upstream Python execution or Studio changes.** This is a feasibility/source-contract stage, not evidence of better music or latency.

## Pinned evidence

Notochord public code commit `a17ddd350e7fe45271b21f0e16672e3abfadb5f0`, https://github.com/Intelligent-Instruments-Lab/notochord . Twelve relevant source/document/license files (152,869bytes) preserved in an archive with Git blob identities and SHA256, independently verified without importing upstream code. Pinned code LICENSE is MIT; this does not independently establish checkpoint-specific or corpus rights for future commercial distribution. No conclusion that personal benchmarking is forbidden follows from the incomplete commercial clearance.

The pinned `notochord-latest.ckpt` alias resolves in code to the older public release asset:
`https://github.com/Intelligent-Instruments-Lab/iil-python-tools/releases/download/notochord-v0.4.0/notochord_lakh_50G_deep.pt`.

HTTP **HEAD only**, no response body read:213,035,415bytes (~203.17MiB),last-modified2022-09-14. This is a file-size observation, not parameter count, inference RAM or minimum-Mac performance. Public release API access failed with proxy403; no publisher checksum or explicit weight/corpus license verified through that interface. Filename `lakh` and README's preprocessing discussion do not establish a verified checkpoint work list, training size or music quality.

The constructor defaults include2-layerGRU/hidden1024, but the loader uses checkpoint-specific configuration; the actual released checkpoint's architecture is **not verified**. Do not estimate actual runtime from current source defaults. Dependency metadata accepts Python3.10–3.13and Torch>=1.13,<2.11, broadly compatible with current research environment versions, but optional packages were not installed or run.

## Interface match and gaps

Native `feed(inst,pitch,time,vel)` consumes **events**, not note rectangles:

- MIDI program0..127 maps to instrument1..128; extra IDs cover drums/anonymous instruments and start tokens.
- `time` is elapsed seconds since the previous event.
- Positive velocity is NoteOn; velocity0is NoteOff.
- Extra keyword arguments are ignored. Passing meter/key/duration as extra kwargs must not be represented as learned conditioning.

`sample(cons=None,order='vtip',predict_end=True)` is the pinned native probabilistic event API, not the current five-head exact-note argmax. One event is not one complete predicted MIDI note. A benchmark must disclose native sampling/constraints and not attribute the whole package difference solely to weights. No new repeat cap or motion correction has been proposed.

A new independent research encoder converts only the observed completed rectangle prefix to explicit NoteOn/NoteOff events and seconds. At touching same-pitch notes, NoteOff precedes the next NoteOn. Initial silence and internal rests are retained. GM mapping, numeric validation, and future-note isolation tested. A decoder exists only to round-trip recorded **input events**, not to claim native prediction support; it rejects missing NoteOff rather than fabricating duration.

The current converter deliberately supports a strict nonoverlapping monophonic subset with exact stored-decimal timing. It rejects chords/overlaps without highest-note flattening or silent retiming; tiny floating-decimal overlaps can also reject. It is **not** coverage-certified for all existing source/project files. Query clock is last known note END; the old backend's query clock is an onset-delta contract. Pending note-offs, overlap/cursor semantics and authentic next predicted NoteOn+matching NoteOff duration remain unresolved before any Studio adapter can be called compatible.

## Loading and next executable benchmark

Upstream convenience loader calls `torch.load(weights_only=False)` and `load_state_dict(strict=False)`. This review does not execute it. A later personal-research baseline needs a pinned binary digest and compatible implementation, safe weights-only reading without an automatic unsafe fallback, and an explicit audit of all missing/unexpected learned keys. A self-computed first-download hash would pin our artifact, not constitute a publisher-signed digest. Do not silently retain random initialized missing parameters and call the model pretrained.

After that, implement the actual one-rectangle inference contract or clearly limit a benchmark to note-on prediction. Use the fixed real-source roster, preserve all sampling seeds/results, compare source fidelity and self-fed failures, record full-request CPU/RAM and eventually actual lowest-Mac latency including decoding. No current evidence establishes <500ms, ordinary-Mac suitability, reduced repeats, musicality or style coverage. No large download or installation is required from the user at this stage.

## Verification/decision

Twelve meaningful synthetic contract tests pass: time/program conversion, same-pitch NoteOff ordering, gaps, future mutation, roundtrip at three tempos, rejecting overlap/chords/invalid inputs, and refusing invented missing/unmatched NoteOffs. A separate source verifier checks all12Git blobs, AST-confirmed feed kwargs behavior, sampling defaults and loader flags. These are representation/static checks, not predictions.

Retain Notochord as an **unqualified research baseline candidate**. Existing v280and earlier failures remain rejected. No model promotion, production backend integration, installer, background schedule or successful training claim.
