# Completed expanded-repertoire comparison v46

All six predeclared runs completed: three paired seeds,512updates/arm,3072total optimizer updates. Each expanded run sampled49152source rows, half from new TRAIN works; observed new group coverage2122/2121/2123of2125eligible training groups. These draws are not full corpus epochs. No test-driven checkpoint/epoch/seed selection, no decoder correction, no Studio change. New TEST32537targets/253groups remains sealed from prediction evaluation.277unit tests pass.

| Outcome (three-seed mean unless stated) | Old-only control | Expanded repertoire |
|---|---:|---:|
| New validation macro-style pitch match | 33.0040% | 34.9105% |
| New validation macro-style pitch NLL (lower better) | 2.04300 | 1.94765 |
| Original validation macro-style pitch match | 30.9724% | 31.9984% |
| Original validation macro-style pitch NLL | 2.19485 | 2.16486 |
| Full24same-pitch outputs on30fixed new contexts, seed42 | 1 | 4 |
| Full24same-pitch outputs on30fixed new contexts, seed43 | 1 | 3 |
| Full24same-pitch outputs on30fixed new contexts, seed44 | 1 | 3 |
| Attack-order same-pitch runs>=8, seeds42/43/44 | 7/5/10 | 7/9/7 |
| Attack-order two-pitch runs>=8, seeds42/43/44 | 4/3/3 | 6/3/4 |

Three paired expanded arms improve source pitchNLL and exact next-pitch match on both old/new validation. This supports a benefit for this source-supervised task, not musicality or broad unseen-test certification. Source-match gains do not resolve iterative completion. Full24same-pitch outputs increase in all three comparisons. The same30composition prompts are reused across arms/seeds; these are not90independent compositions. >=8 is a descriptive stratum, not a universal musical rule. Gap metadata and literal-touching counts remain separate; a short rest cannot hide pitch-order repetition.

For1898new-validation examples with only one observed note (including segmentation resets), source targets actually repeat that note453times=23.8672%. The control's top-ranked pitch repeats it in62.33–65.28%ofcases; expanded in75.24–76.13%. These are argmax-choice rates, NOT model probability calibration. Source pitch match on this context stratum rises slightly (control20.34–21.71%, expanded21.55–22.55%), while the repeated-note bias gets worse. This distinction matters for the user's one-note Tab completion task; aggregate source accuracy alone would miss the regression.

Saved six final checkpoints and progress files in ignored runs/expanded-repertoire-v46. Integrity audit verifies512step provenance, common warm start, immutable pretraining protocol hash, source-frozen prompt selection, unchanged sealed testfile, and reproduces3complete raw trajectories/checkpoint (18total). Reports contain every seed and arm. No claim of Mac latency/RAM certification or trained listener musicality.

Conclusion: do not promote or package this model as the fix. Broader source training helps next-source-note prediction but does not teach stable closed-loop melodic behavior under this objective/budget. This pilot cannot prove that more data or more training never helps; it does show that extending the same claim of success would be unsupported. The next research question is how to train behavior under the model's own histories while preserving legitimate musical repetition and acceptable alternate continuations. Do not relabel unknown listener judgments, reintroduce a hard repetition cap, or tune repeatedly on this evaluation set. No further optimizer process is running after this stage.
