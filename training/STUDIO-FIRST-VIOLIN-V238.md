# Original first-violin staff subset: fixed source-pool comparison

2026-11-21.2048actual new optimizer updates;0new control updates. Failed acceptance, no Studio update.

## What is and is not selected

All12TRAINscores explicitly label original MusicXMLstaff0as Violin1. Verify literal compressed MusicXMLpart-list names and original source hashes, not just a parser-inferred instrument. Select all369admitted supported spans from this staff,20426true successors across the SAME12works. No filtering by target pitch/direction, repetition, quality score or listening preference. Genuine repeated notes and source unsupported-event boundaries remain intact. Reserved works are not selected or queried.

This is an instrument/staff-identity proxy hypothesis, NOTa claim that first violin always carries melody or works as a solo line. It does not solve musical-function annotation. Quartet voices can exchange melodic/accompaniment roles within a part.

## Matched pilot

Reuse v237full-quartet expanded controls and old-only controls, both seeds17/29,0new control updates. Same v203relative parent, full admitted TRAINvocabulary (24duration/66wait/85onsetclasses), model, exact loss, AdamW0.001,clip1,1024updates,60queries,rawdecoder. Candidate keeps the same6oldqueries peroldwork plus30newqueries, work-uniform then target-uniform across ONLYstaff0spans. Same237000+seed source RNG and original old-source draws.

The shared timing vocabulary still includes all TRAINstaff classes, so the change is not confounded by timing-head dimensions; no reserved values enter it. Smaller selected pool changes source-position re-exposure under the same budget. Do not attribute any result exclusively to semantic role. Candidate unique selected positions15043/15079versus v237full-pool24267/24480; these correspond to different pool sizes and authored repetitions can be duplicated.

Fixedfinal1024, unchanged generic gates versus ALLthree references: full-parts expanded final, old-only final and own initial parent; additionally zero direction12/equal-interval8frozen sketches. No favorable seed/checkpoint selection. Full-new/selectedTRAINfit diagnostics do not replace old-retention and raw-failure gates. No requirement to increase fit on accompaniment notes just to pass the selected-source question.

## Result

|Seed|OldTRAINpitch accuracy|SelectedViolin1TRAINfit|All-newTRAINfit|Same8 /12|AB8 /12|Direction12 /12|
|---|---:|---:|---:|---:|---:|---:|
|17|35.06%|25.73%|25.24%|1|0|4|
|29|33.03%|25.97%|25.86%|1|0|10|

Full-parts control directional counts1/10and same8counts1/1. Old-only directional0/2and same8zero. Candidate17removes the full-parts AB8case but adds directional cases1→4;29direction10remains. Both retain same8failure. Mean short-context pitch CE improves0.10042/0.11774versus full-parts controls, yet legitimate-repeat source retention fails;29alsofails onset retention versus that control. Additional old-only/parent criteria remain failed. All24sketches complete24notes, no equal-interval8flag; absence of some patterns does not establish aesthetic quality.

On selected source material, full-parts controls score24.54/25.12%; old-only controls21.04/20.72%. Candidate25.73/25.97%is modestly higher. Source-next fit and a changed staff pool do not demonstrate coherent melodic development or that first violin is the correct annotation. Source-only labels remain one authored continuation, not universal next-note correctness.

## Recovery and verification

The recovery archive includes both complete final model/optimizer/RNGstates, both common parents and frozen protocol. Restore and verify all hashes/1024step counters, initial behavior, every old/full-new/selected source score, development head/length and24raw sketches. Independently replay all30,720old and30,720selected training queries perseed using a linear target-index decoder, and confirm selected staff/work identities/generator states. Original XMLnames verify all12scores. Recompute fixed gates against archived v237controls; control selected-source scores are separate TRAINdiagnostics. No verifier optimization.

Results/weights backed up; no reserved inference, timing-vocabulary leakage or installer. Grieg/sketches are reused development, legacy OpenScoreexposure possible, no blind/cross-style/solo-listening or minimum-Mac latency claim. The supported-span fidelity checks remain valid even though this training strategy fails.

Next implication: staff name alone is not a reliable solution for the user's melodic task under this pilot. Do not call a smaller pool of ensemble notes certified solo melody, delete its true repeats, or keep searching subsets by generated scores. Further source work needs explicitly suitable unaccompanied melodic material or validated musical-function labels; this result does not prove all first-violin material is unsuitable or identify one sole failure cause.
