# Clock-output conflict audit, source-consistency training and fixed decoder replay

2026-11-21. v242source/trace audit0updates; v2432048new optimizer updates; v244decoder audit0updates. No Studio update or promotion.

## v242: compare the correct current duration

Reconstruct19584accepted events from v241traces. Current duration is the ACTUALprevious/user-visible MIDIrectangle, not the next-note duration predicted by head2. Onset head4predicts next attack minus current attack; gap head3predicts silence after current end. For the current monophonic task, source relation is `onset_delta=current_duration+wait`. All6962old+solo TRAINtargets satisfy it within float tolerance. Visible-current metadata retains the known rectangle duration; v241full-rebuild replay had already reproduced cached choices.

Saved predictions sometimes give zero silence but onset_delta shorter than current duration. Thus recorded overlap is present in the model's chosen timing quantities; it is not an output-rendering-only difference. This does not establish why the neural predictions are wrong or prove anything about an installed GUI bug. Monophonic source identity is not a universal ban on musical legato/polyphony.

Independent rectangle-end geometry replay reproduces all event/case overlap counts and witness arithmetic. Implied current-duration-plus-wait is recorded ONLYas a diagnostic, never used to move an output note. No inference or optimizer in this audit.

## v243: train compatibility, leave decoding unchanged

Matched v240expanded control: same v203parent, same25%solo mixture and exact source/length RNG, shared TRAINvocabulary, source loss,1024updates perseed17/29,60queries,AdamW0.001clip1.0new control updates. Current observed duration comes from the sampled source rectangle, not a future duration target.

Add0.1times negative log probability mass where independently predicted onset and wait categories satisfy the source identity. Compatibility grid is computed from causal current duration and existing TRAINvocabulary with1e-6numeric tolerance. Sum `P(onset_j)*P(wait_k)`over compatible pairs. No invented next-note label, extra capacity, new inference mask, moved/clipped note, tied-duration guess or retry. The loss does not make heads a learned joint categorical decoder; independent sampling may still select incompatible marginal values.

Tests verify an independently summed compatibility probability, gradient against an impossible short onset, and explicit error when no TRAINpair exists. Related historical joint-event and gradient-projection experiments are not recast as a new guaranteed remedy.

Fixed final1024, bothseeds, unchanged generic gates versus matched final and initial parent plus zero direction12/equal-interval8required. Full pilot remains FAILED. Old source accuracy is36.65/34.49%and greedy direction12cases3/7 (control3/8); same8/AB8zero in both candidates ANDcontrols, not a solved repetition claim.

Recovery archive includes both complete final optimizer/model/RNGstates, common parents and protocol. Independent source-sampler replay matches46080old+15360solo queries perseed, all913solo positions covered. Hashes,1024AdamWsteps, initial behavior, all old/solo scores, development heads/lengths and24greedy sketches reproduce. The verifier's initially reused source-audit field lookup was corrected to follow the hashed data admission record; no training data/weights/protocol outcomes changed.

## v244: same probability draws, temporal improvement not stable

Freeze candidate hashes, original12prefixes and same8drawseeds before decoder evaluation; reuse saved v241matched-expanded traces. Greedy/pitch-only/full-five-head T1sampling unchanged, no top-k/p, masks, rerolls or postprocessing.408new trajectories/9792accepted events. Separate20%minimum relative OVERLAP-EVENTreduction for BOTHpitch-sampled seeds was frozen before this evaluation (after model training); it does not replace old training/music gates.

|Seed/mode|Old overlap events|New overlap events|Old overlap cases|New overlap cases|
|---|---:|---:|---:|---:|
|17greedy (288events/12cases)|3|3|3|3|
|29greedy (288events/12cases)|0|0|0|0|
|17pitch sampling (2304events/96cases)|35|34|32|32|
|29pitch sampling (2304events/96cases)|24|15|21|12|
|17all-head sampling (2304events/96cases)|395|387|95|96|
|29all-head sampling (2304events/96cases)|397|374|93|95|

Pitch-sampling aggregate overlap CASES53/192→44/192(27.6%→22.9%). EVENTcounts59/4608→49/4608,16.9%reduction. Seed17reduction2.9%,seed2937.5%; both-seed timing screen fails. All-head event counts792→761but cases188→191: do not choose the favorable denominator and call success. All completions retained. Greedy directional cases11/24→10/24remain; this is not coherent melody or independent listening acceptance.

Trace/model/protocol hashes verified; all46080uniform draws replay, independent PythonCDFand full history rebuild reproduce18fixed trajectories. Physical interval/duration/onset/overlap identities and all flags checked. No new reserved model queries or optimization during replay. Raw traces archived compressed, no best-seed deletion. Neither trained models nor sampler are installed in Studio.

## Implication and limits

The measured output timing identity is a useful concrete fault target, but this weak marginal-consistency term does not reliably solve it. It also does not solve persistent direction, phrase development, source-purpose matching or harmonic/music quality. Current monophonic MIDIcontract knows current duration, so future time-representation work should review redundant onset/gap prediction explicitly under a new frozen protocol; do not silently shift generated notes and claim effective training.

Data remain small/reused, no new blind/cross-style claim, independent human listening or minimum-Mac latency certification. Timing-only gains never override failed musical/retention gates or justify an installer.
