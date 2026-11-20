# v201 corpus learning trial, 2026-11-20

The fixed-final candidates fail the existing effectiveness gates for both seeds. They are not promoted or installed, and no installer or accompaniment model is changed.

## Question and frozen experiment

v200 established only memorization of 16 real queries. v201 asks whether broader and longer supervised practice improves source prediction without losing development performance or degenerating during repeated acceptance.

The protocol was saved before optimization. Each seed (17 and 29) starts from its own v198 48-unit control, not the deliberately overfit v200 checkpoint. Both receive 1,024 fresh AdamW updates at learning rate 0.001 and clip norm 1. Each update samples 12 real queries per each of five works. A line is sampled uniformly within its work, then positions uniformly within the line. Requested runtime history length is drawn uniformly from 1, 2, 3, 4, 8, 16, 32. Sampling includes all eight TRAIN lines in the 6,049-position pool; it is not a deterministic complete-epoch traversal. Each seed receives 61,440 queries, covering 5,809 and 5,839 distinct source positions respectively. This uses existing audited material; no new works were collected.

The training history is reconstructed using the shared runtime MIDI representation. Batched queries are numerically and gradient-equivalent to independent runtime calls for both supported model sizes and mixed history lengths. This is a training speed change, not an inference or decoding rule. Tests cover output order and variable lengths, including a one-note history. No fake successor labels, generated-history ground truth, repeat caps, pitch corrections or runtime reranking are introduced.

The comparison is against each unchanged parent. Budget, rate and the history mixture differ jointly, so the result does not isolate the causal effect of any one hyperparameter. Checkpoints are saved every 256 updates with model, optimizer, random generator and curve; only the fixed final update is evaluated as the candidate. No seed or intermediate checkpoint is selected after results. Both seeds must pass the previous full set of repetition, completion, development and source-retention gates, including its minimum-benefit condition.

## Results

| Measure | Seed 17 parent | Seed 17 final | Seed 29 parent | Seed 29 final |
| --- | ---: | ---: | ---: | ---: |
| TRAIN full-history pitch accuracy | 24.91% | 36.49% | 26.68% | 36.01% |
| TRAIN real-repeat accuracy | 1.45% | 11.59% | 5.07% | 13.77% |
| Development 3/4-note pitch accuracy | 17.65% | 13.45% | 23.53% | 19.33% |
| Development 3/4-note pitch CE | 3.1154 | 3.3551 | 3.0437 | 3.1113 |
| Eight-note alternating sketch cases | 0 | 0 | 2 | 2 |

Development accuracy is averaged across the three- and four-note context queries; these are correlated observations of the same 119-position Grieg line. Grieg has never entered this optimization, but has been reused historically for development, so this is not a blind test or evidence of cross-style generalization. Recorded-next-note accuracy is not an aesthetic score or a count of all acceptable alternatives.

All 12 sketches complete 24 acceptances for each seed. Neither candidate produces four-identical sequences on this reused sketch roster. That does not cure or reproduce the user's reported same-note incident. Seed 29 resolves two old alternating cases but introduces two others: the aggregate remains two. Both seeds fail development pitch CE, pitch accuracy retention and onset accuracy retention; seed 29 additionally fails the no-alternation gate. Source fit improves, while this particular development transfer worsens. This is consistent with overfitting or a source/development mismatch, but does not prove a single cause or adequate corpus learning.

## Verification and preservation

The complete regression suite passes 697 tests, including numerical/gradient equivalence for the batched path. This verifies software behavior, not music quality. Independent verification restores the archived checkpoints, checks every optimizer step counter at 1,024, hashes both final states and parents, and replays all sampling draws to the exact saved generator state. There are 2,048 real optimizer updates in total; activity alone is not effectiveness.

`research-archives/studio-corpus-v201/recoverable-v201.tar.gz` preserves both final model/optimizer/generator states, both parents and the exact protocol. Per-seed JSON, the combined report and the verification report are retained alongside it. The verification script is `scripts/verify-studio-corpus-v201.py`. Completed-run guards report zero new updates and avoid silently repeating this trial.

The outcome does not justify another release or claiming that longer training alone fixes musicality. The remaining task is better generalization across works while retaining legitimate repeats and eliminating degenerate continuations, with the acceptance gates unchanged.
