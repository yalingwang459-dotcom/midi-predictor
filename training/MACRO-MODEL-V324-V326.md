# Complete-note model v324–v326: rejected research candidates

Completed 2026-11-26. Studio, backend selection and installers are unchanged. Neither candidate qualifies as musical next-note completion.

## What was actually trained

A fresh 297,884-parameter, two-layer causal GRU learns from the audited v323 complete-note dataset. No Notochord weights, cached features or teacher distributions are used. Inputs are at most 16 observed notes: pitch, observed interval, duration, wait and velocity. Pitch is predicted from the past; duration is conditioned on the selected pitch, and wait on pitch and duration. An interval auxiliary head contributes to training but does not override generated pitches. All parameters are trained. Loss is pitch CE plus 0.25 times duration, wait and interval CE. Temporal training uses gold pitch/duration as autoregressive teacher inputs; temporal source metrics therefore are conditional teacher metrics, not free-running rhythm quality.

The 96-example capacity diagnostic ran 1,000 updates and reached 96/96 pitch accuracy. Two fresh candidates, seeds 17 and 29, each ran 2,000 updates with uniform TRAIN-only batches of 72, balanced by domain and requested context length. These are 4,000 candidate updates, plus 1,000 diagnostic updates. Verification independently replayed all 5,000 operations and matched losses, final weights, optimizer buffers and RNG states exactly. Replays are verification, not additional trained candidates. Future-label perturbations leave pitch logits unchanged.

Data remain 9,315 TRAIN and 1,767 development source positions with six context lengths, from the existing vocal/duet/instrument sources. They are not a newly certified unaccompanied-solo corpus or a fresh final holdout. All 18 positive duration and 11 nonnegative wait labels come from TRAIN. One development position has an out-of-vocabulary wait (six views), retained unchanged; covered-wait NLL is not full-development NLL. Existing licensing and pretrained-corpus limitations of earlier work remain unresolved; no new commercial clearance is claimed.

## Source generalization

Pitch top-1 correct counts (each column uses the same development positions):

| System | Vocal L1 / L2 / L16, n=1,240 each | Rieding L1 / L2 / L16, n=527 each | Vocal L16 exits, n=62 |
|---|---|---|---|
| Earlier known-NoteOn parent | 291 / 269 / 403 | 28 / 70 / 187 | 8 |
| v324 seed 17 | 144 / 242 / 307 | 74 / 74 / 76 | 4 |
| v324 seed 29 | 149 / 291 / 309 | 79 / 63 / 68 | 4 |

The earlier parent is a system reference with a different architecture/history policy, not a weights-only ablation. Both candidates fail the source quality gates. Better short-context instrument accuracy does not compensate for poor long-context accuracy or exit decisions. Neither training-set memorization nor lower NLL alone establishes musicality.

## Native continuation

Each stochastic run samples pitch, duration and wait at temperature 1.0, without repeat caps, rerolls, pitch replacement or postprocessing. There are 110 fixed input/seed cases per candidate, 24 generated complete notes per case. Greedy evaluation uses all three argmax decisions and deduplicates input streams to 55 per candidate. Evaluation protocol was frozen after training completed but before evaluating these metrics; it was not preregistered before training.

Counts below are trajectories containing at least one same-pitch run of length 4, same-pitch run of length 8, or alternating-two-pitch run of length 8:

| Candidate / policy | Primary Same4 / Same8 / AB8 | Short Same4 / Same8 / AB8 |
|---|---|---|
| 17 sampled (80 / 30 cases) | 14 / 0 / 0 | 1 / 0 / 0 |
| 29 sampled (80 / 30 cases) | 14 / 1 / 0 | 3 / 0 / 0 |
| 17 greedy (40 / 15 cases) | 38 / 38 / 2 | 13 / 13 / 0 |
| 29 greedy (40 / 15 cases) | 11 / 11 / 5 | 0 / 0 / 6 |

All 7,920 generated note pairs were structurally checked; 384 selected pairs were independently regenerated exactly. Other pairs were not independently regenerated. Positive duration comes from the output label support, not proof that the model learned musical timing. Sampling changes all three fields, so this comparison does not isolate the causal effect of pitch sampling alone.

The v326 audit reconstructed all 2,640 greedy pitch queries. There were 62 trajectories with Same8. Across the seven repeat decisions in each first Same8 run (434 decisions), repeat probability averaged 0.353186, range 0.188831–0.444430; every value was below 0.5. Thus argmax can keep choosing a repeated pitch even when total alternative probability is larger. This identifies a failure in these frozen trajectories, not a universal root cause or evidence that stochastic output sounds good. No weights or generated notes were changed by this audit.

Cloud CPU, one thread, warm local model calls (100 after 10 warmups): seed 17 upper median 0.968 ms / p95 1.213 ms; seed 29 upper median 1.082 ms / p95 1.535 ms. This excludes loading/network and is not minimum-Mac or end-to-end 500 ms certification.

## Artifacts and next research priority

Reports: `macro-model-v324-*`, `macro-native-v325-*`, `greedy-confidence-v326-*` under `training/reports/`. Three complete model/optimizer/RNG archives (including the non-deployable diagnostic) and manifests are under `training/research-archives/macro-model-v324/`. Dataset and TRAIN vocabulary are separately committed in v323. Intermediate snapshots remain external; this is not a whole-workspace backup.

Next priority is source-role suitability, broader melodic structure and held-out generalization, rather than simply extending these epochs or concealing collapse with repetition rules. Both source accuracy and raw continuation must improve before a new Studio build or user musicality acceptance test. No musicality acceptance is claimed.
