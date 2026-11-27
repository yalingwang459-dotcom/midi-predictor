# v360–v362: verified real continuation supervision, not qualified

2026-11-27. No Studio/backend selection or installer change. Inference continues to produce one next note.

## Preference-mining gate was rejected

v360 first attempted source-versus-model loop preferences from the five existing admitted solo TRAIN groups. Each positive consists of24 consecutive real targets from the same(group,line,target_index+j), with overlapping histories checked. Frozen v358 progress parents generated negative continuations from real source suffixes2/4/8/16. Source positives with same16/AB16 were excluded only for this preference experiment; negatives had to show one of those patterns. This is a weak source/pattern preference, not a human rating or unique melodic oracle. No DEV/Arban/evaluation primer or targeted pitch was inserted.

The frozen minimum was eight negative pairs in every group. It failed, so **the proposed five-group preference training was not run**; no threshold was relaxed and no normal continuation was relabelled bad.

| Group | Seed17 pairs | Seed29 pairs |
|---|---:|---:|
| CPE Bach |4|13|
| Cavallini |16|16|
| Kopprasch |16|16|
| Quantz |0|7|
| Sitt |2|2|

All92 raw pair views were source-checked and all2,208 cached negative notes regenerated exactly. There are90 unique source-position/prefix pairs after truncation aliases; only four negative views have same16, most have AB16. These are not adequate broad same-note preference coverage. Artifacts and failed gate remain under `source-pairs-v360`; zero candidate updates for this stage.

## Separate real-future trial

v361 builds an unfiltered genuine-future dataset instead:17,877 source positions with24 verified adjacent notes, from the existing19,783-position solo TRAIN pool. No generated negatives or source-pattern rejection in this dataset. Group counts: CPE132, Quantz569, Kopprasch9,970, Sitt3,758, Cavallini3,448. These are continuation starts, not new pieces or17,877 independent works. Source license/edition contracts are unchanged.

v362 starts both arms from the same v358 progress model per seed. Four added relative-pitch heads predict real future attacks2,4,8,16 from the current causal hidden state and CURRENT observed pitch anchor. They never receive a future note as input. Main single-note logits/duration/wait use the existing head; extra future heads are not called by native inference. Their initial parameters copy the existing interval head, with neutral current-inference core.

Both arms retain the same72-example complete-note main objective at coefficient1 and18 sparse-context extras at0.25. They additionally share five authentic current queries per step, one per source group, at requested lengths2/4/8/16 with complete-note loss0.25. Only treatment adds coefficient0.25 mean CE across four actual future-pitch targets. Both compute the same heads/labels and have identical architecture/input budgets. Future-head weight decay is zero, so control future parameters remain exactly at initialization; shared encoder can still evolve. Fresh AdamW1e-4, fixed per-step RNG,600steps per arm×two seeds=2,400 actual candidate updates. All seeds/final checkpoints reported, no checkpoint cherry-picking.

This revisits older future-note/v113/v191 supervision in the current complete-note lineage, not a new algorithm or guaranteed cure. The rejected preference experiment and this genuine-label auxiliary experiment have distinct assumptions. Adding future-head losses is not sequence-level preference learning on the model's bad rollout states.

## Results: reject adoption

| Arm | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Exact exit /62 | Ordinary greedy max new same | Exact64 max new same |
|---|---:|---:|---:|---:|---:|---:|
| Control17 |318|134|18|9|24|64|
| Future17 |314|135|21|9|24|64|
| Control29 |310|121|18|8|8|8|
| Future29 |315|122|21|8|24|64|

All satisfy old/new TRAIN exit/continuation gates. Auxiliary prediction does learn: last100 shared TRAIN-query mean future CE falls4.006→3.311 in seed17 and3.922→3.215 in seed29. This is TRAIN fitting of future pitch targets, not held-out music quality. Genuine repetition improves against matched controls, but source/current-note gains are mixed and strong looping persists.

Both future arms generate64 new C4 on the frozen exact two-C4 prefix (`short2-input9-stream17`, each input0.375seconds). Seed29 control has no24-note same run, so treatment introduces a regression, not a fix. Exact64 AB8 cases fall22→10 and1→0 versus controls while same-note locking appears/remains. Reducing two-note oscillation by becoming constant is not musical recovery. The inherited failure label `progress64/generated24` refers here to all55 exact original prefixes extended to64, not only the older eight synthetic probes.

The main output does not directly consume future-head forecasts; only the encoder is shared. Better auxiliary CE therefore cannot be assumed to improve greedy first-note decisions. Conversely, this trial does not prove every future-conditioned architecture or real-source sequence objective fails. No proposed follow-up is certified by this result. Reused DEV/primers are not blind tests; Rieding remains one work with correlated views. No human listening, minimum-Mac latency or commercial approval.

## Verification and preserved checkpoints

All2,400 updates independently replayed exactly across processes, including all loss terms, token counts, RNG hashes, final weights and optimizer. Four complete initial/final/optimizer archives verified. All429,048 future links (17,877×24) independently checked against original source targets and adjacent observed pitches; all auxiliary draws are TRAIN-only and one-per-group. Current-inference core is neutral initially; unused control future heads remain unchanged.

Independent raw-note curves verify169,632 queries (max NLL difference3.765e-7);2,640 scalar repetition decisions checked. All17,568 final ordinary/F5 pairs are structurally and visibly checked;1,056 selected pairs regenerated exactly. All14,080 exact64 pairs checked with their first24 matching ordinary traces;768 selected exact64 pairs regenerated exactly. Other pairs are not claimed independently regenerated. Machine receipts: `source-pairs-v360-verification.json` and `real-future-v362-verification.json` under `reports/`.

Full states and source-chain data are preserved; intermediate checkpoints remain external, not a complete workspace backup. No installation or release.
