# Four-work matched continuation v187

The v186 prospective development allocation is retained unchanged. TRAIN now contains whole Op50 principal melody, four BWV1013 movements (one work), Quantz Gieddes I17 Allegro's flute line and Foster Slumber My Darling's vocal line: four works, seven complete lines, 5,265 next-attack rows. Grieg's whole Op5 collection stays development-only in this lineage; its119 source positions do not enter training, class definitions or replay requests. Historical research TRAIN reuse is documented; this is not a historically untouched final evaluation. Existing v112 and Boismortier reservations remain unchanged. Accompanied voice roles are retained, not relabeled unaccompanied melodies.

Both arms resume the **same v185 two-work step1792 model/AdamW/RNG** for each seed17/29. Architecture, current-visible metadata, duration/onset vocabularies, loss weights and clipping are unchanged. The two additional TRAIN lines require no new timing classes. Each run adds256updates×64queries; four runs total **1,024 new updates**. Control samples32Op50+32Bach; treatment samples16Op50+16Bach+16Quantz+16Foster. One Bach movement is uniformly chosen per update and positions are sampled with replacement using a separate fixed generator. Equal update/query counts do not mean equal FLOPs or unchanged exposure to the common works. This tests the stated source-mixture intervention.

Training only uses real source prefixes and their source successors. Generated histories never receive source-successor targets. There are no output bans, repetition penalties, reranking, resampling, forced exits, note deletion or runtime correction. Raw argmax output and all error stops remain in feedback archives. Current future tied total duration remains hidden.

## Evaluation and verification

All models are evaluated at a fixed step2048, without selecting a checkpoint using Grieg. The independent119-query development procedure and explicit timing masks from v186 are reused. Five unknown silence labels and three unknown onset labels remain masked and counted, with no development-derived vocabulary expansion. Teacher-query accuracy/cross entropy are not listening scores.

Each model has ten fixed Op50 prefixes and twelve other-source prefixes (two per Bach movement, two Quantz, two Foster), each up to160generated attacks. These are reused source probes, not new independent compositions. Pair comparisons separately restrict to cases where **both** models finish160 to expose early-stop bias. Raw same24 and alternating-two-pitch-cycle8 counts are diagnostics, not universal compositional rules.

All eight intermediate/final model/AdamW/RNG checkpoints are retained at1920/2048. `verify-four-work-v187.py` replays each final128updates bitexactly (512verificationupdates, not extra fitted candidates), including optimizer moments/RNG, and reproduces40Op50 raw rollouts. `verify-development-v187.py` independently recomputes476source-query labels/masks and20head scores from archived logits, checking unchanged checkpoint hashes. Twelve source-prefix model queries independently check causal visibility. Existing650tests pass.

Run `train-four-work-v187.py`, `evaluate-development-v187.py`, `verify-development-v187.py`, `audit-four-work-v187-rollouts.py`, `verify-four-work-v187.py`, then `summarize-four-work-v187.py` using the research Python environment. A complete training report causes the training command to perform zero further updates. No Studio/backend/installer change or latency certification.

## Fixed-step results

| Measure, mean across two seeds unless probe count | Two-work control | Four-work mixture |
| --- | ---: | ---: |
| Grieg development exact next-pitch accuracy | 7.98% | 16.39% |
| Grieg pitch cross entropy | 3.5899 | 2.9934 |
| Grieg total-duration accuracy,119covered positions | 13.87% | 39.08% |
| Grieg onset accuracy,116/119covered positions | 13.79% | 41.38% |
| Op50 TRAIN pitch accuracy | 79.61% | 76.56% |
| Quantz pitch accuracy (control transfer / treatment TRAIN fit) | 6.86% | 21.71% |
| Foster pitch accuracy (control transfer / treatment TRAIN fit) | 6.07% | 64.49% |
| Op50 raw probes completing160 | 14/20 | 19/20 |
| Op50 probes with alternating two-pitch cycle8 | 12/20 | 19/20 |
| Op50 probes with24identical consecutive generated pitches | 0/20 | 0/20 |
| Additional-source probes completing160 | 22/24 | 23/24 |
| Additional-source probes with alternating cycle8 | 17/24 | 18/24 |

Early-stop exposure differs. In the14paired Op50 probes completing160in both arms, cycle8occurs in12control versus14treatment. Among21paired complete other-source probes it occurs in15versus16. No improvement in the cycling goal is established. All88raw probes have no same24run, but that does not imply good melody. Original-source generated overlaps fall73→52and silence/onset conflicts141→119, while other-source overlaps rise34→60and conflicts56→226; timing effects are mixed.

There is a real, limited development-query improvement on one Grieg vocal work (pitch seed17:control7/119→20/119;seed29:12/119→19/119). This does not establish independent-composition quality, broad genre transfer, or listener preference. Grieg's old research TRAIN history and prospective development status remain explicit. Conditional timing scores omit the documented unknown categories. Original Bach/Op50 exposure is lower in the mixture; their lower fit alone cannot identify a forgetting mechanism.

Decision: **NO PROMOTION**. Retain the data and improved transfer signal, but reject this fixed four-work mixture as a solution to raw cycling or musicity. More updates on the same mixture are not justified as a cure. Further research should separate source-mixture/exposure effects from generated-history instability, preserve the frozen development boundary, and require raw continuation/listening evidence before any Studio upgrade. No runtime patch or installer is produced.
