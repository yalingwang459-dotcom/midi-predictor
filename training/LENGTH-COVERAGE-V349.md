# v349: actual input-length coverage audit

2026-11-27. Zero optimizer updates; descriptive audit after v348 training, not a replacement acceptance gate or fresh held-out test.

The next-note interface can query every history length1..16. Source rows were deliberately expanded to requested lengths1,2,3,4,8,16. Other effective lengths arise from source fragments that have fewer notes than requested. Counting nominal views alone conceals their repeated truncation aliases.

The audit counts unique source positions at each actual length, separately by domain/split, and counts actual supervised and generated-query lengths in v348. An independent verifier reconstructs all185,190 lengths directly from compressed raw records and solo positions, without reading the tensor cache; all unique-position and sampler counts agree.

| TRAIN domain | Actual4 | Actual5 | Actual6 | Actual7 | Actual8 | Actual13 | Actual16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old vocal |4570|204|202|202|3758|198|2174|
| Torinesi |4489|52|52|52|4281|52|3865|
| Expanded solo |19543|80|80|80|19223|80|18583|

These are source positions, not independent works. The expanded solo80 reflect available line/span starts in five collection/work groups. Requested-length aliases are collapsed for this table; source targets are unchanged.

In v348 seed17, main+extra direct supervision includes364 length13 views, while feedback generation queries length13 2,921 times. Seed29 has356 direct length13 views versus2,862 generated queries. Most feedback generation at lengths5/6/7 and13/14/15 is detached: the pitch readout is not directly trained by those intermediate generated decisions. GRU states and shared weights still receive BPTT gradients from longer contexts; these lengths are sparse, not wholly untrained.

This is a concrete coverage hypothesis, not proof of the loop cause. Same-pitch rollouts can persist after reaching the well-covered16-note observer, and source density alone does not establish music quality. v348 source-aligned targets after changed past pitches also remain only weak recovery labels.

Next controlled experiment should keep the same source positions, true successors and budget while comparing the six-length sampler with authentic last-L histories across1..16; retain the known TRAIN exit/continuation capability and evaluate all lengths, native loops, legitimate repeats and F5. This requires a newly frozen matched protocol. No synthetic F5 successor, inference cap or claim that coverage automatically solves repetition.

Receipts: `reports/length-coverage-v349-audit.json`, `reports/length-coverage-v349-verification.json`. No Studio/backend/installer change, music/Mac/blind/commercial approval.
