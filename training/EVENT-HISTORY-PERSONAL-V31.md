# Complete event-history continuation v31

Personal research, no installer or desktop replacement. No repeat caps, pitch penalties, sampling or inference corrections.

## Hypothesis fixed before training

v19 replaced three past pitches but retained source timing/velocity and supervised only the final source target. v26's future-head task did not feed generated events back into the predictor. Neither tests the present comparison: complete greedy-generated events as subsequent inputs, with a next-event loss at every step.

Use v29 TRAIN data and the same selected v30 repaired checkpoint for each seed42/43/44. Main batch96, balanced32/style, ordinary pitchCE+.25 each of gap/duration/velocity CE. Auxiliary12, balanced4/style, requires more than four observed notes. Withhold the last four source observations, keeping a nonempty observed prefix. Supervise five next events (the four withheld observations, then the original target). Append four events: teacher arm appends actual already-supervised source events; self-fed arm appends its own greedy pitch, rest, duration, velocity and derived phase. Absolute target pitch is reindexed against the actual last input pitch in each arm. Labels never enter self-fed predictor inputs. Source phase is revealed only after the corresponding true event is appended in the teacher arm.

Both arms perform identical extra eval/no-grad prediction passes and train-mode loss forwards; teacher arm discards generated events. Same main/aux sampling seeds and dropout stream. No gradients pass through discrete generated events. Auxiliary mean loss over five steps has coefficient.5. Four epochs x104updates =416updates,39,936 main presentations and4,992 auxiliary histories per arm;19,968 generated events and24,960 auxiliary supervised events. AdamW1e-4 linearly to2e-5,weight decay.01,clip1. All302,050parameters trainable. Select lowest original validation macro pitchNLL including epoch0; never select on the known F5 case or test rollouts. Raw duration1..96ticks, rest0..48ticks, all128legal MIDI pitches, same existing event task bounds.

This is source-ordinal imitation under generated history, not verified counterfactual composition: the source continuation may no longer musically fit a divergent generated history. This is an experimental limitation and a possible reason for failure. Short source context and existing POP metric uncertainty remain. No human phrase labels are invented. Velocity labels are corpus-normalized, not newly learned expressive performance annotations. The same imperfect, previously inspected holdouts remain; they are not a fresh generalization or listening benchmark.

## Verification and acceptance

Tests check that changing all withheld source attributes changes supervision but never the self-fed model's observed inputs; appended generated attributes/phase are checked exactly; teacher forcing only reveals past events; source tensors and model mode are preserved; gradients reach trainable parameters. Compare all seeds, source match, known pop:428 and all eight fixed timed24-note raw continuations. A moved loop, repeated two-note pattern or mechanical scale is not a musicality pass. No promotion based on source exact match alone, no Mac latency certification.

## Longer-horizon addition before reviewing paired test/rollout results

The four-event training horizon alone cannot directly expose the full known24-event failure. Add a separately reported, prespecified24-event pair rather than treating a short unroll as proof of long stability. Same v30 warm starts/data/validation selection, main96,4epochs104updates. Long auxiliary batch3(1/style), requiring>24observed notes; withhold last24observations and supervise25source-ordinal targets, append24complete events. This supplies1,248histories,29,952generated events and31,200auxiliary supervised events per arm. Loss is still mean across steps with coefficient.5, not a24fold loss multiplier.

Each horizon has its own matched teacher/self-fed comparison. Long and short arms differ in eligible source contexts and auxiliary batch/compute; direct horizon comparisons cannot isolate horizon alone. Both are reported, with no test-driven selection between them. Output folder for the long pair is `training/runs/event-history-long-personal-v31`. Short runs already launched before this addition continue unchanged under their original protocol. This addition was motivated by covering the previously defined24-step failure, before inspecting either matched comparison's heldout result.

## Short-horizon completed result

Teacher-forced selectedepochs4/4/4, macro test pitch match29.861%; self-fed selected0/0/0 (unchanged v30 warm starts),29.791%. Unselected self-fed final checkpoints average29.378%, so the unchanged selection does not conceal a source-match improvement. Known pop:428 selected generated touching repeats are teacher2/5/8 versus unchanged self3/5/3.

The unselected self-fed final checkpoints still have long touching identical-note runs: folk:30 seed42=17, quartet:8437280 seed43=19, and folk:47 seed43=14. Thus this is not rejected merely for missing an exact source note; raw continuations also retain degeneration or move it to another work. Some individual cases improve, which is not a global fix.

Recorded self-fed training histories differ from source in15,302/15,400/15,280of19,968generated pitches,4,189/4,095/4,160gaps,9,526/9,405/9,478durations. Generated velocity differs0times because this corpus is normalized and already predicted correctly; velocity was predicted, not copied. These counts verify that the experiment actually exposed the model to changed rhythm as well as changed pitch. They are not musical-quality measures.

## Long-horizon completed result

| Horizon/arm | Selected epochs42/43/44 | Selected macro test pitch match | Unselected final macro test pitch match | Selected pop:428 touching same-pitch runs |
|---|---|---:|---:|---|
| 4 teacher |4/4/4|29.861%|29.861%|2/5/8|
| 4 self-fed |0/0/0|29.791%|29.378%|3/5/3|
| 24 teacher |4/4/0|29.896%|29.841%|2/5/3|
| 24 self-fed |0/0/0|29.791%|28.996%|3/5/3|

All self-fed selected checkpoints are unchanged warm starts, so selected outputs must not be called newly learned improvements. Inspecting the unselected final24-step models separately shows genuine behavioral changes: seed42's Mozart K333-3 touching repeat drops24→6 and pop:256 drops23→6; seed43's quartet:8437280 drops19→5. However seed42's folk:30 worsens1→16; seed43's folk:47 remains13(previous14). Seed44's pop:428 has no touching same-pitch repetitions in the final model (a rest separates the first two MIDI74attacks), but the pitch sequence starts74,74,72,74,72,74 and settles into74/72alternation. Its repeated-three-interval-pattern rate is85.714%. Thus the final models fail the intended musical behavior checks, not only the validation selection criterion. Whole-prompt event sequences are recorded; do not count rests as touching attacks or rename a different-pitch loop a fix.

The final24-step self-fed mean source pitch match falls0.795percentage points from the29.791% warm start. Its24-step teacher control is29.896% selected (difference from unchanged self-selected checkpoint0.105pp); these are small, repeatedly inspected-set measurements, not listening scores. Increasing horizon also changes source eligibility, batching and compute, so cross-horizon differences do not uniquely establish a horizon effect.

Per24-step self-fed arm,1,248histories/29,952generated events/31,200supervised next events were verified. Changed pitches25,325/25,345/25,447; changed gaps6,896/6,891/6,699; changed durations15,412/15,279/15,092; changed velocities0(corpus-normalized). This verifies complete generated histories were actually used. Each horizon has three independently seeded matched pairs;12models were trained total.

## Decision and limits

No promotion, installed weight change, decoder correction, or installer. Preserve both selected and unselected final checkpoints/reports; no post-test arm, loss, horizon or checkpoint is chosen for deployment. This trial tests source-ordinal imitation on self-generated complete histories. It does not prove that all on-policy/sequence training is ineffective, or that the source-label mismatch alone caused the observed regression. A source continuation that fits the real preceding melody is not automatically an expert answer for a changed preceding melody; that unresolved target-validity limitation remains.

Next research should explicitly address sequence-level targets rather than assume that more self-fed steps or more epochs resolve that mismatch. If comparing actual source continuations against model-generated trajectories, retain genuine repeated-note source music as valid positives and disclose that source-versus-generated labels are a corpus prior, not human musical-preference annotations. No such contrastive/preference training has been run in this step.

Reports: `training/reports/event-history-personal-v31-evaluation.json` and `training/reports/event-history-long-personal-v31-evaluation.json`. Model files remain ignored under `training/runs`. All243Python tests passed; targeted future-attribute/target-mutation tests passed after strengthening the leak check. Real attention-model forward/backward checks passed for both4-step arms and24-step self-fed training. No gradients pass through discrete appended events by design. No Mac latency or listening certification was performed. The training inputs remain bounded to64events; generated-event histories are not additionally cropped to26quarters here, matching these raw rollout diagnostics rather than certifying every desktop context policy.
