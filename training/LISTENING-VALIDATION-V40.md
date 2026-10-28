# Listening-first diagnostic v40 — no training

Status: human ratings received and analyzed; see LISTENER-FEEDBACK-PATTERNS-V41.md. Zero optimizer updates, no new objective validated, no Studio/backend/weights/installer change. The purpose is to stop treating source-match/proxy scores as musicality before another training run.

## Fixed small set

TRAIN source only,3ordinary contexts (classical/pop/traditional) plus2unedited source controls containing genuine repeated/alternating attacks. Source selection is by work/target hash within declared length/structure strata, not by a model quality score. Controls are source excerpts, not automatically good labels. Final5contexts have5distinctcomposition IDs; an unreleased draft with two Mozart movements from one composition was retired before any human ratings, to avoid future cross-composition split ambiguity. No draft was sent to the listener.

8observed prefix notes followed by24events per candidate. One candidate is a real source continuation, one the fixed v39width160seed42model's own-history24greedy event continuation, and one constructed constant/alternating-pitch continuation with source rhythm/velocity. Constructed cases are NOT auto-labeled unmusical. Model seed fixed before source selection. Genuine source controls have8touching same-pitch attacks and9touching alternating attacks; they test false rejection of musical repetition, not a mathematical proof against every count shortcut.

Anonymous A/B/C permutation uses fixed seed204040. Candidate origins and current pitch-only/joint24-event log scores are stored separately, not in the listening page's candidate labels. Source-credit appendix lists works without letter assignment. A listener may mark multiple candidates natural, all unnatural, or unsure; source/model/constructed status never determines the human label. Full provenance/raw events remain in ignored training/runs/listening-validation-v40/private-manifest.json; tracked key omits raw event arrays/prefix notes and retains IDs,source positions,scores,origin mapping for reproducibility. Do not open the key before anonymous review.

Audio: same unchangedGeneralUserGS2.0.3 piano via offlineFluidSynth,100BPM,identical global gain,reverb/chorus disabled; source/model rhythm and note velocities retained. Every candidate has exactly the same8prefix note events. Rendered excerpts are not original recordings and not the native Studio renderer. Personal noncommercial source restrictions and attribution apply; credits/fullSF2license embedded in the self-contained HTML and README. No review material enters the explicit desktop package whitelist.

## Feedback gate

This is a tiny diagnostic holdout for comparing a target's scores to human acceptability, NOT a training dataset. Do not tune a scorer on these labels then report agreement as validation; do not put source cases from the same composition into different future preference-fit/evaluation groups. These are TRAIN-sourced notes already seen during predictor training, not unseen-music generalization; new objective/preference labels have not been collected or used.

First obtain listener labels. evaluate-listening-ratings.py validates schema/case/letter membership, keeps unsure unknown, allows every origin to be accepted/rejected, and compares current pitch-only and joint-likelihood ordering on natural-versus-unnatural pairs within each context. All-accepted/all-rejected/all-unsure contexts create no forced preference pair; remain explicit in summaries rather than being silently discarded. Pairs from the same context are correlated. Agreement on five cases is only a smoke check, never proof of a good new objective or permission to launch large-scale training automatically. Clear disagreement on accepted repetition or rejected mechanical continuation disqualifies a score as the sole musicality acceptance target. A next candidate target needs separate fit data and additional evaluation before scaling.

## Concrete artifact and verification

training/review/listening-v40.html,about1.57MB,self-contained15MP3clips; each7.2–16.85seconds. No web service/install/API key needed; download the singleHTML and open locally. Per-clip natural/unnatural/unsure labels export as JSON, with a text-copy fallback and local-browser persistence. The page does not submit ratings over the network.

264Python tests passed,including5new label-parser tests: unknown is not rejected,all-positive/all-negative/unknown produce no fabricated pair,anyletter can be preferred,missing/duplicate/wrong-schema cases rejected,and invalid labels rejected. Node syntax check passed for embeddedJS (no real-browser interaction test claimed). All15MP3decoded successfully throughFFmpeg,finite nonzeroPCM,no clipping,maximum decoded peak0.84064. Exact sharedprefixevents,5composition uniqueness,15embedded audios,and raw-note omission from tracked key asserted. SHA256/audio lengths/peaks are in listening-validation-v40-status.json. Source/model files remain unchanged.

Scripts make-listening-validation.py and evaluate-listening-ratings.py; helpers listening_audio.py/listening_review.py. After ratings arrive, use `python scripts/evaluate-listening-ratings.py --ratings path/to/export.json`. Until then,no human score agreement or musical-quality improvement is reported.


Feedback update:3natural/9unnatural/3unsure. Onlycase2supplies2explicit within-context contrast pairs; no unknown label is converted to rejection. An initial report interpreted touching-only counts as no melodic repetition in case2C; this was corrected after the listener pointed out its repetition. It actually has24D4attacks separated by2tickgaps. Existing page/audio/candidate identities are unchanged; tracked key now adds attack-order/gap descriptors,not new scores or labels. Human labels remain diagnostic holdout,0training updates. Source excerpts/controls are not automatically approved examples. No new objective validated.
