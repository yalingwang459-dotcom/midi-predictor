# v181: fixed-weight history sensitivity, no new training

2026-11-14. Both saved v180persistent1280models remain unchanged. This diagnostic tests whether older recurrent information can influence decisions; it is not a generation rule, new objective or musicality certificate. Same single TRAINwork/reused free probes, no independent validation.

## What is removed

At each query, reset recurrent state before the lastLobserved events (L=1/2/4/8/16/32/64/128), preserving those events' exact input vectors. Lcounts the current attack. The entering inter-onset interval is deliberately retained, so evenL1has the currently observed interval/clock; this is NOTthe native window formatter's first-interval reset and not a claim of pitch-only inference. Current duration remains masked. Resetting state can be out of the training distribution; changes show sensitivity, not uniquely identify a failure cause.

True-source checks cover all851queries per seed; a lengthLsummary includes only positions with actual older context (851-Lcases). True next-pitch NLL/correctness is evaluated ONLYon these original source histories. Generated checks use all20preserved cases at fixedsteps0/8/24/64/96/128/159when present. Early-stop missing points are not replaced. Generated gradients target the model's OWNchosen pitch-class log probability, never the original score's successor. Original source labels are not assigned to diverged/generated histories.

## Results

At the SAME723true-source positions with>128events, removing the earlier state changes pitch argmax91times inseed17and2times inseed29. Mean pitch probability total-variation changes are.1203/.0005, and true-source NLL increases1.2229/.0001. This contradicts a blanket conclusion that both models ignore all older history; behavior differs strongly across seeds. It does not establish that the information is musical or generalizable. Local gradients on five predeclared true-source positions also vary, so no single effective-memory cutoff is asserted.

Secondary generated summaries use a common length-only cohort: ALL85selected query points with>128observed attacks, regardless of output quality. This avoids comparing different eligibility sets acrossL. Initialstep0is separated from late own-history steps>=64. The late matched cohort has55queries (still containing source seed context in full memory):

| Retained observed events | Pitch argmax changes after reset | Mean pitch distribution TV |
|---|---:|---:|
|8|16/55|.3395|
|16|11/55|.2054|
|32|5/55|.1061|
|64|4/55|.0935|
|128|2/55|.0427|

Thus44/55late choices stay the same after keeping16events, but11dochange and probability distributions can shift even without a changed winner. Neither 'memory has no effect' nor 'more memory solves the loops' is supported. These are local fixed-weight counterfactuals; no reset is installed into playback and no changed output is ranked as better music.

Both model sources/protocol hashes and complete generated comparison records are retained. Independent direct sliced-sequence queries check48cases against the batched reset implementation; source eligibility and gradient fraction ranges/monotonicity are checked. The matched-cohort summaries were added after observing differing length eligibility counts, use a fixed>128length criterion only, and do not select outcomes. Four new unit tests cover native full-prefix equivalence, removed-history isolation, current-duration hiding and finite nonzero past sensitivity. Full regression:645unittest tests pass.

Artifacts: `reports/history-use-v181-protocol.json`, `history-use-v181.json`, `history-use-v181-verification.json`; `research-archives/history-use-v181/`contains full per-generated-query comparisons and logs.0optimizer updates; no model promotion/Studio/backend/installer/background change. Further model/trajectory or repertoire experiments require controlled evaluation, not assumptions that adding layers/history alone will cure musicality.
