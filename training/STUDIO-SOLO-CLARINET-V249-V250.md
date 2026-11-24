# Solo clarinet source coverage audit, 2026-11-24

No training, model queries, Studio update or installer. The source search and compiler verification are complete; the proposed repeated-note replay coverage gap is **not** filled.

## Collected material

Acquired all five Cavallini Thirty Caprices files present at MutopiaProject revision2144afd6f52d56c5b6995b8b589ef1268b3139f0: Nos.1,3,4,7,8. This is five pieces from one collection, not all30caprices and not five independent split groups. No pieces were chosen by looking at model outputs or desired pattern counts. All original headers identify clarinet, Classical, Carl Fisher1909, typesetter Garrett Fitzgerald, and explicitly declare the typesetting Public Domain. Raw sources/attribution are archived. Existing training data with BY-SA terms remains separate; these declarations do not change the status of earlier weights.

These are single-staff technical solo caprices, not evidence of listener-approved musicality, broad style coverage or aesthetic gold. Historical text identity search found no Cavallini hits in project reports/scripts, but no exhaustive freshness claim is made. The entire collection, all editions and unacquired numbers, is one quarantined_training_candidate_NOT_admitted group.

## Compiler recovery and semantics

v249 preserves the initial attempt: Nos.4,7,8 compile successfully; Nos.1,3 fail because a legacy Scheme visual beaming function is unavailable in LilyPond2.24.3. Both failures nevertheless emit MIDI, which is retained with the logs and original converted input. v250 removes exactly one known override-auto-beam-setting call from each failed converted input. Full MIDI-message lists and ticks-per-quarter are identical before/after this visual compatibility edit, independently verified. No pitches, durations, ties, repeats, tempo or emitted attacks were modified.

Source repeat notation is unfolded at the score root. Whole pieces with grace/include notation, polyphony, malformed attacks or meter changes are excluded rather than repaired/extracted. These five accepted candidates contain compiled **performance MIDI attacks and durations/gaps**, including articulation and tied sustain; they are not certified written-symbol/tie/grace observer datasets. No highest-note voice extraction or cross-piece stitching is used. Training admission still requires a deliberate decision about this duration contract and source sampling.

## Counts

| Piece | Next-note targets | Adjacent same-pitch targets | Maximum same-pitch run |
|---|---:|---:|---:|
|CavalliniNo1|495|8|2|
|CavalliniNo3|624|0|1|
|CavalliniNo4|808|4|2|
|CavalliniNo7|840|0|1|
|CavalliniNo8|801|0|1|

Combined:3573attacks,3568actual successors,12adjacent same-pitch targets,464source direction exits and1142direction continuations after three strict same-sign intervals. All12two-note same-pitch contexts exit on the next attack. No three-, four- or eight-identical-note context has a genuine next-note target. There are **zero** four-note repeat exits and **zero** continuations. Merely collecting these3568targets therefore cannot activate the repetition strata proposed in v248.

The protocol's coverage requirement was fixed before compilation/counting. It fails; the files remain quarantined and `training_ready=false`. No model weights were loaded or updated. This is a failed coverage preflight, not a failed training run. The absence of these patterns is **not proof that sparse repeat coverage causes the model's loops**, and adding legitimate long repeats would not automatically teach recovery from pathological generated loops. Future investigation must distinguish source support, source fidelity, self-feedback drift and actual listener judgments; do not keep increasing an arbitrary required repeated-note run length or fabricate successor labels.

## Independent verification

All five original public-domain declarations and source hashes, nested archive hashes,3573MIDIattacks,3568adjacent targets, rational duration/onset/gap labels, all short-repeat counts and60runtime history parity cases independently checked. Both visual-fix MIDI identity pairs verified from archived bytes. Five complete candidate sequences were checked against1512existing TRAIN/reserved candidate lines (7560pairs) for exact whole-span interval/duration/onset/gap equality, with no matches. This is not approximate motif matching, an exhaustive lineage audit or proof of novelty. No reserved model queries were made; existing split identities remain unchanged.

Nine focused coverage/replay tests pass, including terminal runs without an invented successor, legitimate repeat continuations, short repeats not relabelled as long, and separate pieces not joined into artificial contexts. The recoverable source/compiler archives include original failures and converted/adapted inputs. All collection-level quarantine and no-promotion flags remain in the reports.

The initial GitHub API request failed under network policy; a pinned shallow Git checkout succeeded. No environment configuration was changed. Reproduction needs the pinned repository only to reacquire original sources; archived bytes suffice for verification and compiler replay.
