# v264 — fixed-pilot cross-bar preflight

No training, model loading, installation or promotion. Same 19-score v263 roster; no new score contents or heldout sources. Nine scores retain eligible segments; two previously role-eligible scores are quarantined in full for navigation. Eight retain the previous role exclusions.

Complete measures are joined in score order. Rests, ties and grace notes split segments; incomplete/unsupported measures are excluded and split continuity. No tie-chain merging, pickup reconstruction, polyphonic flattening or repeat traversal is claimed. Explicit chromatic/octave transposition is applied; double transposition is unsupported. Meter/transposition changes break continuity. This is a conservative extraction preflight, not complete-song MIDI conversion or train admission.

1,283 retained notes independently match music21 9.7.1 on sounding pitch, local measure offset and duration. Seven synthetic tests cover cross-bar exit, legitimate continued repeats, incomplete-measure breaks, rests, tied-note boundaries, transposition and navigation rejection. Matching retained notes does not validate omitted notes or global performance timing.

Six actual four-same-pitch contexts were found: five exits and one continuation; four windows cross a bar. These are coverage observations, not model accuracy or musicality gains. Repeated runs can contribute overlapping windows, not independent examples. Small coverage remains insufficient to claim the same-note problem is solved.

Initial independent import incorrectly passed compressed MXL bytes to a plain XML parser. That failed run and logs are preserved; importer now parses a temporary .mxl file, using the identical frozen source bodies. No roster replacement or model-dependent selection. music21 dynamic-wedge warnings are preserved in the log; dynamics are not validated by this preflight.

Next: source extraction admission still requires global canonical-work/content dedup, runtime timing/phase codec checks, and a frozen larger sample if coverage expansion is needed. Vocal melodies remain accompanied-song material, not standalone instrumental gold. Source license declarations do not clear old weights or all underlying compositions globally. Studio remains untouched.
