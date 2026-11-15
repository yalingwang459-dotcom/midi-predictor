# Source ABA replay replication v189

v188 found raw argmax cycling alongside distributed alternative probability mass, with a source extension/exit tradeoff. This trial tests **source replay**, not a runtime correction. It explicitly replicates the sampling idea in `REPEAT-REPLAY-V125.md` on the current four-work causal representation and **ABA two-pitch** histories rather than v125's AAA identical-pitch histories. It is not presented as a novel or previously proven cure; prior retention/generalization costs remain relevant.

## Fixed comparison

Both seeds17/29 start from corresponding v187 **four-work step2048** checkpoints, including identical model/AdamW/RNG. Heads, vocabularies, loss weights and clipping are unchanged. Both arms train256updates×64queries:16queries per work per step (Op50,BWV1013,Quantz,Foster). Bach's whole movement is chosen uniformly and identically across arms. Each work contributes8shared uniform positions plus8additional positions: uniform complete-source positions/control, or uniform positions from that line's entire observed-ABA pool/treatment. Position sampling uses replacement and a separate fixed generator. Each run sees4,096queries per work, with8,192exact shared normal query IDs between arms.

Pool selection uses the already observed last three pitches **A,B,A with A≠B**, never the source successor class or a model prediction. All876eligible source positions are retained:757actual exits,119legitimate continuations to B. Natural successor frequencies are retained **within each selected source line**, not artificially balanced; work/movement sampling still changes global frequencies. No exit-only quota, negative loop label or deletion of legitimate repetition is introduced. Equal work/query/update budgets are not equal prefix-token/FLOP budgets. The4389non-ABA source positions are separately scored for retention.

All seven complete source lines remain in the same four TRAIN groups. Entire GriegOp5 stays prospective development-only in this lineage. Historical research TRAIN reuse and original evaluation reservations remain explicit. Generated histories receive no original-score successor labels. No pitch bans, caps, forced exits, grouped selection, reranking, resampling, repetition penalty, source retrieval or runtime repair occurs. The final2304checkpoint is fixed; no best seed or intermediate checkpoint is selected for deployment.

## Evidence retained

All four runs save model, AdamW, RNG and curves at2176/2304. Real-source scores distinguish **exact next-pitch** on exits from merely choosing something other than B;119true extension targets are checked separately. All4389nonpool source predictions are recoverable from complete-source correct counts minus the exact pool counts, with integer rounding of stored float accuracies.

Four final checkpoints are evaluated on Grieg's119positions, using unchanged explicit masks for5unknown silence and3unknown onset labels. These conditional teacher scores are not musicality judgments. All88reused feedback probes (10Op50+12other-source prefixes per model,up to160attacks) preserve raw outputs and early stops. Matched both-complete cohorts account for differential exposure. No listening approval or minimum-MacBook latency is claimed.

`verify-aba-replay-v189.py` independently reconstructs pool membership and true target categories, checks per-work counts/shared query IDs, bitexactly replays final128updates of all four runs (512verificationupdates, not additional fitted candidates), and reproduces40Op50raw feedback probes. `verify-development-v189.py` independently recomputes476source labels/masks and20head scores and checks checkpoint hashes. Twelve independent model/prefix queries check causal visibility. Existing650tests pass. The training command is idempotent after a complete report. No Studio/backend/installer/background-job change.

## Fixed-final results

| Measure, mean across seeds or explicit probe count | Uniform control | ABA replay |
| --- | ---: | ---: |
| Actual source exit next pitch correct /757, seed17 | 253 | 341 |
| Actual source exit next pitch correct /757, seed29 | 239 | 329 |
| Mean exact exit-pitch accuracy | 32.50% | 44.25% |
| True extensions retained /119, seed17 | 80 | 86 |
| True extensions retained /119, seed29 | 85 | 83 |
| Mean4389nonpool source pitch accuracy | 36.48% | 32.41% |
| Grieg development pitch accuracy | 16.81% | 15.55% |
| Grieg pitch cross entropy | 3.1378 | 3.1926 |
| Op50 probes with alternating cycle8 by160 | 16/20 | 13/20 |
| Op50 probes completing160 | 15/20 | 20/20 |
| Other-source probes with alternating cycle8 | 6/24 | 5/24 |
| Other-source probes completing160 | 21/24 | 20/24 |

The source-pool gain is real but costs other source predictions and this small prospective development baseline. Nonpool counts were independently recomputed directly from all5265raw source targets for every final model (`verify-aba-source-metrics-v189.py`), not merely accepted from subtraction. Source counts are position-weighted, not independent work-level measurements.

All88raw probes have no24identical-pitch run, but other failures remain. On Op50, generated overlaps rise53→79and silence/onset-head conflicts121→163. On other sources overlaps rise132→160and conflicts369→362. These counts do not certify rhythm or musicity.

For the15Op50pairs where **both** models complete160, cycle8falls12→11:4cases lose the cycle,3newly gain it,8retain it. For19paired complete other-source cases, cycle8falls6→4:5lose it,3newly gain it,1retains it,10have neither. Identities of every transition are retained in the summary report; neither outcome group is removed. These are structural diagnostics on reused probes, not judgments that all cyclic music is bad or all noncyclic outputs sound good. No good seed or intermediate milestone is selected.

Decision: **NO PROMOTION**. This scoped replication improves real ABA exit fitting and some free-loop cases, but does not solve the repetition/musicity goal and introduces failures. Retain normal/development costs rather than continuing the same replay ratio or presenting source-pool accuracy as musicality. Any next intervention needs to preserve these separate cohorts and explain what new hypothesis it tests; a runtime correction, exit-only penalty or extra rounds alone are not justified by this result.
