# v162: explicit soloist execution witnesses

Research only, 2026-11-13. No model queries, optimizer updates, admission, installation or installer changes.

Official convert-ly converted all 20 pinned Beethoven Op.40/50 files into separate copies. Original hashes remain unchanged. The observer records both Voice and Staff identities at the current timestep; it does not infer a melody from pitch. All source contexts are archived, including accompaniment.

Four whole-score/isolated-principal compiler pairs preserve every native MIDI message when observation is enabled. Across whole-score and isolated Staff `five`, complete written-event sequences and Voice identities match as multisets: Op.40 has 679 written noteheads (8 grace notes, 12 tie markers); Op.50 has 867 (20 grace notes, 15 tie markers). These counts are not training-example counts.

The independently named `five:` MIDI track has 667 attacks in Op.40 and 852 in Op.50. Channel numbers are ignored only for this cross-compilation comparison; timing, message order, pitch and velocity are retained. Op.50 matches all 1,704 note messages. Op.40 differs in 8 of 1,334 messages; exact timestamps are saved in the verification report. Do not equate matching written notation or attack counts with identical performance. The initial strict comparison correctly stopped at this mismatch; the verifier now records it as an explicit failed readiness gate, without rewriting either performance.

The existing strict monophonic tie/grace codec rejects every principal context: two Op.40 streams contain simultaneous source music events; other streams and Op.50 fail the unresolved main-clock gap/overlap check. Late-starting Voice streams are not complete standalone phrases, so these rejections do not prove corrupt scores. Op.50 also explicitly contains afterGrace expressions. Nothing is deleted or replaced to pass the codec. No claim is made that tie-marker counts alone establish tie correspondences.

Readiness remains false. Next work must establish a source-supported polyphonic/grace/tie causal target contract, explain the Op.40 performance differences, and finish historical canonical/split clearance. A named soloist part is not proof that every passage is an independent lead melody. No new Beethoven training has occurred and no musical-quality improvement has been established.

Artifacts: `reports/principal-execution-v162-protocol.json`, `reports/principal-execution-v162.json`, `reports/principal-execution-v162-verification.json`; immutable originals in v161 and converted/compiler/trace witnesses under `research-archives/principal-execution-v162/`.

Validation: 588 unittest tests passed. The initial pytest invocation failed because pytest is not installed; the repository unittest suite was then executed successfully. Independent verifier re-read all traces and 40 original/converted file hashes, checked four full observer/native message comparisons, and retained the Op.40 mismatch.
