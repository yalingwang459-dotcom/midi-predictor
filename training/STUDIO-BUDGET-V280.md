# v280 — exact continuation to5.48expanded-vocal epochs, rejected

**8,192actual NEW experimental updates**, four existingv276models each continue2,048steps from their saved optimizer counter1,024to3,072. This counter refers to the v276training phase, not the entire ancestry of each model. Additional1,024optimizer steps are independent verification replays on disposable copies, not new experimental candidates. No installer, Studio update or efficacy approval.

## Why this fixed test

v276expanded vocal targets had each appeared1or2times (1.83epochs); repeated source replay/architecture changes spread updates across different models, not one long training run. v277deliberate181-context fitting reached95.6–97.8%but caused regressions; v278retained more broad behavior but failed exits/directional continuation; v279real-source-prefix tests still failed. Prior v159true continuation improved some source fits yet failed overall musicality. Thus this stage tests a finite budget hypothesis, not a new cure or proof more training is sufficient.

Continue BOTHseeds and BOTHv276arms, including old-vocal controls, from exact parent weights,AdamWmoments/counters,TorchRNG,oldwork sampler RNG,complete vocal permutation/cursor/RNG and context-length RNG. Same model,source data,vocabulary,48legacy+12vocal query budget,source5headloss,learningrate0.001,clip1andrawargmax. No fresh optimizer, new loss, output rule, target repair, source addition or checkpoint/seed selection.

Budget fixed before optimization: end3,072, save recovery milestones1,536/2,048/2,560/3,072. Outcomes evaluated at fixed final; no favorable intermediate selected. Inherit generic source/dev/casewise retention gates against matched control, immediate parent and original ancestral initial state, source repeat gate, and additionally freeze v279's26TRAINreal-prefix cases (all complete24,no extra Same8/AB8/Direction12/constant8versus references). Reused data/tests remain nonblind. Personal research rights and finite lineage/dedup limitations unchanged.

## State/exposure proof and recovery

All16new milestone optimizer counters and full source sampler states reconstruct from original seeds; final vocal draws36,864/run. Old-vocal targets each appear34or35times (~34.58epochs); expanded6,728targets each appear5or6times (~5.48epochs). Equal update/query budgets, not equal source epochs. No missing first-epoch exposure or optimizer restart explains this experiment away, but5.48epochs is not a general convergence guarantee.

Independently replay update1,024→1,536for BOTHseed17arms with independently reconstructed source streams: model weights and complete AdamW state match actual1,536checkpoints **bit-exactly**, along with sampler state. All4parents plus16continued checkpoints including optimizer/RNG/permutation states preserved in7.1MiBrecoverable archive. Completed-invocation test reports0newupdates and preserves report/protocol/archive hashes and mtimes. Originalv276andother experiments remain immutable.

## One-step/source outcomes

| Seed | Arm | Added-source pitch accuracy at1,024 →3,072 |
|---|---|---|
|17|old-vocal control|26.05% →27.15%|
|17|expanded|30.41% →34.48%|
|29|old-vocal control|27.48% →27.62%|
|29|expanded|31.26% →34.71%|

On85new actual source exits under requested16context, expanded wrong-same predictions move85→84and82→80; exact exit pitches move0→1and2→5. On67legitimate continuations, correctness moves66→67and63→66. Continued repetition learns better, source exit discrimination remains poor. At final, matched controls have69/57wrong-same and5/8exact exits. Both candidates fail the additional source gate. This is TRAINsource fidelity, not unique musical correctness or generalization.

Fixed12short-prefix finals: expanded17has1Same8and2Direction12; expanded29has2Same8and0Direction12. BOTHgenerate24additionalF4(MIDI65) from `same3`;29also introduces a longF5run in`repeat3`. Resolving direction counts does not solve the core behavior; generic gates fail.

## Frozen real-prefix results

Same26TRAINcollection source prefixes, actualmeter/duration,16observednotes then24self-fed next-note accepts. No source future fed into generation. Reference has1Same8but0AB8/Direction12/constant8. No new source selection or reserved queries.

| Seed | Endpoint | Raw Same8 /26 | Extra Same8 vs reference /26 | AB8 /26 | Direction12 /26 | Teacher-forced source correct /624 |
|---|---|---|---|---|---|---|
|17|expanded parent1,024|2|2|0|14|226|
|17|control3,072|4|4|0|12|246|
|17|expanded3,072|4|4|1|6|249|
|29|expanded parent1,024|4|4|0|12|215|
|29|control3,072|0|0|0|13|235|
|29|expanded3,072|9|8|0|7|251|

All156trajectories complete24. Extra same-pitch failures worsen2→4and4→8in expanded endpoints, despite better source matching and fewer directional flags. Raw Same8andextra counts differ forseed29because one case also repeats in the reference; legitimate repeated source notes are not blanket-banned. Counts overlap, not independent statistical trials or listener scores.

Independent verification replays all3,744actual generated events including pitch/onset/duration andclasses, reconstructs all source targets and flags, and checks nativecache/full rebuild parity. Source-realism comparison is TRAINdiagnosis, not heldout music-quality approval. Strict unchanged gates and both seeds reject; no favorable old-control29zeroSame8result selected.

## Decision

Reject all proposed promotion. This exact recipe's additional budget improves some source metrics while worsening real-prefix repetition. It does not prove more training can never help, but does not support another identical continuation or claiming a music-quality fix. Any next hypothesis must address why source exit learning and self-fed behavior diverge without hiding failure behind source accuracy, single-seed selection, repeat caps or new test-case selection. Studio remains unchanged; no background schedule is created.
