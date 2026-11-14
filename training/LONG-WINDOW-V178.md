# v178: matched64/128attack windows, loop remedy rejected

2026-11-14. Same isolated singleOp.50TRAIN-only sandbox; no new/global source admission or independent heldout works. Bothseeds17/29restore the same corresponding v176past-duration768parent, including AdamW/RNG. Two arms differ only in visible history maximum64or128. Model parameter shapes/count, labels, source-ID continuation schedule, optimizer/loss/clipping and256update budget768→1024match. Four×256=1,024NEWupdates. Equal update/sample budget is NOTequal token/FLOP cost: longer windows process more context. All13predeclared source-prefix checks and actual851row64batch bit-exact comparison pass before optimization; all851long visible prefixes are independently audited afterward.

`long_attack_window.py` leaves frozen v176code intact. Its64formatter matches original input tensors exactly;128retains older actual observed attacks. Current duration remains hidden, pending seed durations stay unknown and cropped first intervals remain unknown. Model weights/optimizer shapes are unchanged; history-window configuration is not a trainable parameter. The generation protocol uses raw argmax, retains every failure, and extends ALL40reused-source probes to160steps, recording both first96and full160metrics. No clamping, output repair or repeat ban.

| Across bothseeds |64window|128window|
|---|---:|---:|
| Same-source TRAIN pitch accuracy |67.27%|66.27%|
| Reaches96attacks |14/20|19/20|
| Completes160attacks |13/20|18/20|
| Invalid raw pitch stops by160 |7/20|2/20|
| Alternating-two-pitch cycle8seen by96 |12/20|14/20|
| Alternating-two-pitch cycle8seen by160 |15/20|15/20|
| Same24seen by160 |0/20|0/20|
| Generated→generated overlap rate |83/2574=3.22%|161/3048=5.28%|
| Silence/onset-head disagreement rate |179/2574=6.95%|300/3048=9.84%|

Timing rates use actual generated→generated transitions so longer completed histories do not inflate counts alone. Early stops remain failures and censor trajectories; neither lower loop counts nor different rates establish musicality/generalization. Long history improves completion, but not loop incidence, source pitch fit or timing conflict rate. Positive silence-head detections are only3/4of23in64and3/3of23in128. These are same-work TRAINdiagnostics, not cross-style quality.

## Exact-state recurrence, including the longer horizon

Independent reconstruction audits actual configured64/128input tensors AND semantic finite state across each whole configured window, including currently masked duration. Exact repeats occur in6/2064cases and9/20128cases within160steps. The latter higher count is not an effect-size estimate: differing early-stop censoring and trajectories limit comparison. All repeated fingerprints also reproduce identical raw classes.

The same candidate256, in BOTHseeds, repeats at55→79with64window and119→143with128window (24stepperiod). That is a64stepdelay in full-state recurrence, NOTits removal. Checking only96steps would miss the128repeat. This extends v177's narrow mechanistic observation without claiming all loops have one cause. Merely enlarging a cropped, stateless recurrent window does not fix these tested cases.

Decision: NO_PROMOTION. Preserve improved-completion checkpoints for research, but do not call them musically usable or overwrite Studio. A useful future hypothesis must address learned longer-term trajectory/exit behavior and rare timing transitions, while retaining legitimate source oscillations and repeats; no hard-loop correction is installed.

Four new unit tests verify frozen64equivalence, genuine visibility of older history, current-duration/first-interval masking, equal state shapes and equal short-input logits at shared weights.637unittest tests pass. Four896→1024replays verify512optimizer steps bit-exact; all40raw160step histories replay exactly and expanded visible-prefix checks cover851rows. Completed invocation performs0newupdates. Evidence: `reports/long-window-v178*.json`; all896/1024model+AdamW+RNG snapshots, raw160outputs and logs in `research-archives/long-window-v178/`.

No cross-work/latency/musicity certification, installer, Studio/backend update or background job.
