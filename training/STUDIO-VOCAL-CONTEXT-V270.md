# v270 — broader-corpus repetition/context diagnostic

Zero optimizer updates, four frozen v269 endpoints, all 29 real four-equal-pitch source contexts (16 exits, 13 continuations). 580 source queries use independently rebuilt observed prefixes with requested lengths 1,4,8,16,32. Every query agrees with the actual cached model route on classes and probabilities (maximum error 3.58e-7, established tolerance 2e-5). No repairs, synthetic next-note targets or response-based case selection.

Strict natural pairing requires same collection, same observed window length, identical final four executed model inputs and differing earlier inputs. **Zero pairs and zero full-input aliases** were found. No matching condition was relaxed to obtain a result. Therefore this corpus cannot support the proposed controlled equal-suffix/different-past comparison under this contract. This is absence of matched data, not evidence that older context is ignored, labels are unobservable, or the model has no musical memory. Prior horn matched-pair and contrastive-loss failures remain relevant; do not present their approach as newly solved here.

| Endpoint | Requested history | Actual exits wrongly predicted as repeats /16 | Actual continued repeats correct /13 |
|---|---|---|---|
|expanded17|1|5|10|
|expanded17|4|15|13|
|expanded17|8|14|13|
|expanded17|16|13|13|
|expanded17|32|13|13|
|expanded29|1|5|10|
|expanded29|4|16|13|
|expanded29|8|14|12|
|expanded29|16|14|11|
|expanded29|32|14|11|

At16, exact source exit pitch accuracy is only1/16 for each expanded endpoint, versus1/16 and2/16 in controls. Source-specific fidelity differs from unique aesthetic correctness; these are TRAIN excerpts, not blind musicality tests. The fixed expansion intervention increased same-pitch errors even on real source prefixes, so this observed failure is not confined to generated contexts. It does not prove the only root cause or that diverse training in general cannot work.

Requested length32 supplies more actual observed notes than16 in only10/29 contexts (eight have32, one17, one20 notes). The other19 do not gain context. Aggregate scores remain unchanged from16 to32; this finite result does not establish that longer histories are generally useless. Truncation also resets relative-input boundary features, so length changes do not isolate semantic memory alone.

Verification reconstructs source pitch targets, context eligibility, grouping/pairs, every summary and effective history distributions from preserved traces. No source or model changes, new heldout model queries, performance claim, installer or Studio update. Next intervention must distinguish source exits from continuations under materially different evidence; neither another identical training run nor a cap on repeat output is justified as a fix.
