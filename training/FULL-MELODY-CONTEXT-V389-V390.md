# Ordinary-melody context supervision, v389–v390

Research only. This trial uses the independently verified [v388 instrumental-history bank](INSTRUMENTAL-HISTORY-V388.md). The earlier readout trial increased access to older input but failed generation/retention tests. This comparison instead asks whether ordinary-melody long-context supervision helps. No Studio/backend/installer changes are made.

## What changes, and what is held constant

Both arms initialize from the corresponding v383 long parent, with the same 1,372,192 parameters and unchanged raw factorized next-pitch/duration/gap decoder. There is no added readout head. Both use the original 64-note history representation, including its last-16-aligned reused position embeddings and full observed same-pitch progress. Observed total event count and elapsed-line-time fields in v388 are **not** model inputs. There is no repetition cap, reroll, substituted pitch, retrieved continuation or new output mask.

Every step retains the same main/short rehearsal, actual future auxiliary, trajectory preference and 32 actual repeat-anchor targets. The repeat-anchor bank supplies the same up-to-64 observed history to **both** arms. A new batch adds 25 actual instrumental next events: five from each admitted collection group. At exactly the same new target slots, control receives up to 16 genuine past events and long receives up to 64. **Native generation uses 64 in both arms.** Thus the only input difference is the new supervised batch's valid past length, rather than conflating training coverage with a different native window.

The new loss is pitch CE plus 0.25 times duration/gap/interval CE, multiplied by 0.25 overall in both arms. Duration is conditioned on the actual next pitch and gap on actual pitch/duration during training, as in the existing factorized objective; native inference still chooses pitch, duration, then gap without future labels. The added branch evaluates without dropout, matching the existing anchor/preference branch; main rehearsal's training/dropout and random streams remain matched. Optimizer, clipping, source labels and coefficients match. Sequence/token work intentionally differs; identical wall time/backward-operation count is not claimed.

## Source and budget limits

There are 19,783 already-admitted instrumental TRAIN positions in 80 admitted lines from five collection groups. These are not new works or 80 independent compositions. No repeated-prefix or 24-future availability filter is applied. Original observation contracts, credits, personal-research scope and protected-group exclusions remain. Some lines are notation-observer spans and others admitted compiled monophonic performances; no equivalence or unaccompanied aesthetic-gold status is invented. No stitching across their original boundaries occurs. "Background" labels describe the absence of the selected repeated-prefix pattern, not expressive musical quality. The admitted collections include studies/caprices; belonging to a classical catalogue is not evidence that every source position fits the user's intended melodic character.

The budget is fixed before training: seeds 17 and 29, two arms, 400 updates each = 1,600 new optimizer updates. Each new branch has 10,000 target slots and exposes **6,913 distinct positions per seed**, not all 19,783. Each source group receives 2,000 slots. Small groups repeat complete shuffled epochs while larger groups receive a subset; identities differ across seeds. This is a limited matched coverage pilot, not exhaustive training or newly broad repertoire. Existing repeat anchors are retained rather than drowned in a bank with only 100 genuine repeat-continuation targets.

Preflight independently checks all 39,766 new feature contexts against original source-derived inputs, all 19,783 pitch/duration/gap/interval labels against existing canonical tensors, all 1,111,722 up-to-64 input-event occurrences and actual repeated suffixes. Original last-16 inputs are exact, and both input conditions have identical targets and full observed progress. Models have identical initial dictionaries and parameter counts. The raw native architecture is unchanged; no new minimum-Mac or application/network latency measurement is claimed.

## Verification and acceptance

The old v367 benchmark remains frozen rather than ratcheting down to a regressed parent. Old unambiguous TRAIN exit 70%/continuation 90% fit, source/NLL/ordinary native/F5 retention and all 64-note gates remain. The 55 known timed greedy primers are also checked for 128 generated notes: Same8/AB8 and exact recurring input states within that horizon must be zero. A long repeated phrase is not automatically bad music; exact recurrence is a separate diagnostic and a finite test is not musicality certification. Previously used DEV and primers are regressions, not fresh blind tests.

The independent checker reconstructs source features, labels, frozen-parent references and matched draws; exactly replays all optimizer updates and compares per-step loss/token/RNG traces, final weights and optimizer state; independently verifies raw curves and scalar repeat decisions; checks every archived generated event/metric and exactly regenerates selected ordinary/F5/64/128 cases. Other generated pairs are not independently neurally regenerated. Producer reports preserve their historical replay-pending flag; the separate completed receipt supersedes it without rewriting frozen training records.

v390 separately evaluates fitted parents and candidates on the whole used instrumental TRAIN bank with the same final weights under 16/64 input. It reports pitch accuracy, teacher-conditioned duration/gap accuracy, raw joint pitch/duration/gap exactness and the full supervised objective. Joint exactness is independently checked against free factorized greedy decoding; velocity is not modeled. "Unexposed" means absent only from this new 25-target branch: the same position may have appeared in old short rehearsal or a parent. This is not fresh holdout or a new acceptance gate. Source-fit improvement alone cannot qualify a candidate.

The fit audit records context-free majority pitch/duration/gap baselines and their class distributions. A high gap or duration accuracy can reflect an imbalanced corpus rather than learned musical rhythm; the raw joint event metric and continuous generation remain separate checks. These descriptive baselines are not new training labels or post-hoc acceptance gates.

## Completed fixed-budget results

| Seed | Arm | TRAIN exit /271 | TRAIN continue /66 | Old DEV /1240 | Rieding /527 | Genuine repeat /63 | Max same in 128 | Same8 cases | AB8 cases | Exact cycles /55 | Failed gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | parent | 208 | 65 | 308 | 153 | 19 | 6 | 0 | 2 | 18 | 14 |
| 17 | control | 245 | 66 | 293 | 156 | 22 | 5 | 0 | 3 | 34 | 16 |
| 17 | long | 246 | 66 | 292 | 157 | 21 | 5 | 0 | 6 | 31 | 16 |
| 29 | parent | 214 | 65 | 340 | 142 | 22 | 14 | 5 | 2 | 51 | 21 |
| 29 | control | 242 | 66 | 320 | 147 | 22 | 10 | 4 | 53 | 48 | 22 |
| 29 | long | 245 | 66 | 320 | 146 | 22 | 10 | 1 | 55 | 50 | 22 |

4 of 4 new models fail the frozen local gates. Parent rows have no v389 update and are already trained models, not untrained baselines. Control/long comparisons match 400 updates each; parent comparisons are retention checks, not a causal budget comparison. No musicality, fresh-blind or minimum-Mac approval is inferred from any training score, and no candidate is installed.

Independent replay completed all 1,600 updates exactly, including each loss/token/RNG trace, final parameters and optimizer state. Four initial/final/optimizer archives verified. There were 39,766 new-context and 19,783 full-note-label checks;24,184 independent old/new anchor-fit queries;113088 raw source-curve queries;2640 scalar repeat decisions. Checked/regenerated ordinary+F5 pairs: 17568/1056; exact 64: 14080/768; exact 128: 28160/1536. Remaining pairs were not independently neurally regenerated.

Context-free timing baselines: always predicting zero gap matches 17224 of 19,783 targets. The modal duration is 1/4 quarter-note units (a sixteenth note for 1/4), matching 9695 targets. These corpus imbalances do not establish a sole cause of the failures; they limit what isolated timing accuracy means.

## Whole used instrumental-bank fit (v390)

237,396 read-only source queries compare six fitted models under 16/64 input with fixed weights. These are TRAIN positions, not fresh validation. Individual duration/gap counts are teacher-conditioned; the joint pitch/duration/gap count is explicitly checked against free greedy decoding. Velocity is outside the modeled target. The weighted supervised objective includes interval auxiliary CE and is not labeled joint-event NLL.

| Seed | Fitted arm | Evaluation past | Pitch /19783 | Joint event /19783 | Supervised objective | Pitch on positions unexposed to new branch /12870 |
|---|---|---:|---:|---:|---:|---:|
| 17 | parent | 16 | 7952 | 4820 | 3.066303 | 5099 |
| 17 | parent | 64 | 7910 | 4785 | 3.078471 | 5076 |
| 17 | control | 16 | 8276 | 5074 | 2.973353 | 5210 |
| 17 | control | 64 | 8276 | 5042 | 2.977384 | 5218 |
| 17 | long | 16 | 8262 | 5077 | 2.977746 | 5190 |
| 17 | long | 64 | 8264 | 5035 | 2.971882 | 5197 |
| 29 | parent | 16 | 7875 | 4677 | 3.060847 | 5031 |
| 29 | parent | 64 | 7883 | 4676 | 3.057323 | 5051 |
| 29 | control | 16 | 8201 | 4912 | 2.988872 | 5141 |
| 29 | control | 64 | 8238 | 4914 | 2.986223 | 5164 |
| 29 | long | 16 | 8209 | 4899 | 2.994919 | 5143 |
| 29 | long | 64 | 8238 | 4916 | 2.984809 | 5156 |

Unexposed means only the new 25-target branch; these positions may have appeared in older short-input rehearsal, repeat anchors or parent training. Source-fit changes, input sensitivity and a lower failure count in one seed do not establish improved music. The bank is now actually consumed by this experiment, but only 6,913 unique positions per seed receive new-branch exposure; do not describe all 19,783 as newly trained. Further work must use the measured closed-loop and retention results, rather than treating a wider context or lower teacher loss as success.

Next work is recorded in [the prospective baseline plan](NEXT-BASELINE-RESEARCH.md). The [public-baseline inventory](PUBLIC-BASELINES-V391.md) has only partial primary-document evidence; no replacement checkpoint was loaded or benchmarked. Neither document claims another training run has occurred.
