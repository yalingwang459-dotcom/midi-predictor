# Fixed matched pilot with newly admitted quartet spans

2026-11-21.4096actual new optimizer updates. Failed pilot; no Studio installation or model promotion.

## Design fixed before optimization

Common v203relative MIDI parents, same model/initial states, old6049position pool and admitted v236TRAINpool1312spans/12work groups/73017positions. Union timing vocabulary built ONLYfrom old+newTRAIN:24durations/66waits/85onset intervals. Both arms share it with semantic old rows preserved and added weights0/bias-8. Initial raw sketches reproduce original parent; timing softmax normalization changes equally in both arms. No extra feature, direction loss, retrieval, oversampling of target classes, note repair or decoder rule.

Seeds17/29×old_only/expanded×1024updates =4096. Fresh AdamW0.001, clipping1,batch60. Old source generator identical across arms. Control takes12queries per each of5old works; expanded keeps first6same queries peroldwork plus30new queries. New work chosen uniformly from12, then true target uniformly across that work's cumulative span lengths, then usual1/2/3/4/8/16/32suffix distribution. This avoids making a short span as likely as a long span, without deleting authored repetitions. Effective old exposure is halved in expansion arm: fixed optimization budget is matched, old/new exposure allocation is intentionally different. Thus not an isolated effect of corpus cardinality alone.

No reserved model or vocabulary queries:118spans/3eligible works and fourth designated reserved work remain untouched. Sitt/Arban/Loeillet are not added here. Legacy OpenScore exposure remains possible; new data are quartet parts, NOTunaccompanied solo aesthetic annotations or newly certified blind sources. Source cuts never become ENDlabels or stitched successors.

Fixed final1024, both seeds, unchanged generic source/dev/raw-sketch gates versus matched final control AND initial parent, plus zero direction12/equal-interval8 and >=0.02newTRAINaccuracy benefit. No checkpoint selection, target-based filtering or gate relaxation.

## Results

|Seed/arm|OldTRAIN pitch accuracy|NewTRAIN pitch accuracy|Same8cases /12|AB8cases /12|Direction12cases /12|
|---|---:|---:|---:|---:|---:|
|17old_only|36.90%|18.33%|0|0|0|
|17expanded|34.04%|27.69%|1|1|1|
|29old_only|35.53%|18.15%|0|0|2|
|29expanded|31.58%|28.15%|1|0|10|

All sketches complete24notes. NewTRAINfit improves9.36/10.00percentage points, but old source retention fails and raw same-note/directional failures increase. Seed17also fails duration retention. Both show better mean short-context pitch CE versus matched controls within this reused development set, but that does not compensate for the failed structural/source checks or establish musicality. No reserved evaluation is opened to rescue this failure. Parent checks and both-seed acceptance remain failed.

Each expanded run actually samples30720new queries, covering24267and24480distinct source positions respectively (about one third of the73017pool), not exhaustive training of all material. Distinct source positions can still be musically duplicated across authored voices/repetitions. This pilot does not prove larger corpora cannot help, nor that more steps alone would solve it.

## Source composition diagnostic, not a new rule

Old source same-pitch targets138/6049=2.28%; new pool10530/73017=14.42%, expected15.45%under work-uniform sampling. New original staff-index repeat fractions are8.68/15.00/16.50/18.91%. Staff0is not automatically a human-certified melody annotation. Quartet voices have different functions; repeated bass/inner notes can be correct music, and these are not evidence of source defects. This measured distribution shift is NOTa causal proof of the generated loops and does not authorize deleting real same-note targets. Data roles must match the intended melodic task; do not just optimize a lower repetition statistic.

## Verification and recovery

Source-position sampler tests verify a bijection between a work's real targets and its cumulative index, and reject reserved/invalid indices. Independent verifier replays all original and new random draws using a separate linear source-index implementation, confirms all12work exposures, final generators and TRAIN-only vocabulary. Restore both parents and all4complete final model+optimizer states from2.1MiB recovery archive; verify hashes and every1024step AdamWcounter. Recompute all old/newTRAINscores, every development head/length, initial raw behavior and48frozen rollouts. Gates independently recomputed, no verifier optimization.

Checkpoint256/512/768/1024states remain local; complete final states/parents/protocol are committed for recovery. Reports distinguish optimizer activity from effective music improvement. No human listening approval, standalone classical-melody validation, cross-style generalization or minimum-Mac end-to-end latency certificate. No installer.

Next research must address melody-role matching and raw multi-accept behavior rather than assuming more ensemble notes solve a solo continuation task. Do not move any reserved work into training, cherry-pick the better seed, filter by desired target direction/repetition, or relabel generated histories with unrelated source futures.
