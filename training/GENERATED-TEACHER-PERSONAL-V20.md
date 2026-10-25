# Teacher labels of generated training contexts — 2026-10-24

Personal noncommercial mixed-source research. Same v16source restrictions (DCML
NC-SA, POP underlying song rights, music21individual encoding permissions) apply;
not commercially cleared. No installer, app update, source/weight redistribution
or new source download for this experiment.

## Changed supervision

v19treated the original future note as the answer after three generated pitches;
that surrogate did not improve the loop. Here a verified larger teacher reads the
changed context itself and supplies a128pitch distribution. The original next note
is neither used as this auxiliary target nor presented to the teacher. Ground-truth
next-event CEon unchanged main training examples remains unchanged.

Use cached SkyTNT/midi-model-tv2o-medium, revision
0f8f265d4330f4e46527ac2313200254c5757f5f, weight SHA256
82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83.
The engine strictly verifies weight/config; Apache2model-card/code notice does not
clear mixed music for commercial use. No randomly initialized substitute.

## Source validation preflight and cache

Reuse the exact previously cached64validation distributions/repertoire from v14.
Verify file checksum and original indices. The expanded v16validation bytes remain
identical to v12; the actual cache source was independently checked with the full
training-only expansion guard. The cache builder now also explicitly verifies this
mapping before future reproduction. Against the current seed42v17student:

| Source validation subset | Teacher accuracy | Student accuracy |
| --- | --- | --- |
| Classical64 | 46.875% | 23.438% |
| Pop64 | 39.063% | 14.063% |
| Traditional64 | 54.688% | 42.188% |

Pass criterion: higher mean pitch accuracy and no style lower on this exact paired
subset. This does NOTcertify teacher labels on changed contexts or pleasant music.
Teacher pretraining overlap with validation music is unknown. These are not full
test scores and cannot be compared directly to the full-test33%student metrics.

Select96TRAINcontexts/style (288total), requiring>=4observed notes and representable
teacher timing. Fixed source-group round robin and source-position hashes before
teacher inference. From each, seed42v17student greedily generates the last3pitches,
with original observed rhythm retained, exactly as v19. Remove ALLfuture tokens
and target metadata before constructing teacher input. Preserve source meter/phase;
validate equality of teacher/student observed features. Reject rounding overlaps,
never clip notes to make them fit. Group exact sequence lengths for teacher batches.

Teacher uses observed context only, fixed120BPM/piano, and its OWNgreedy next onset
within past end plus0..2quarter rest. Extract128pitch logits at that onset, not a
full-event distribution or marginal over onsets. No loop guard, repetition penalty,
key/chord/phrase oracle or original future onset guides it. Cache288sets of features,
last pitches and teacher logits with checksums; no validation/test teacher targets
are added to training. Initial teacher/student top-pitch agreement155/288=53.819%:
different labels exist, but disagreement is not evidence of greater musical quality.
The fixed seed42generated-context distribution may poorly represent other students
or later updated states. This is offline dataset aggregation, not online DAgger.

## Matched student experiment

Three seeds42/43/44, two arms teacherKL0vs1,T2. Both start from matching v17selected
retention states (450,607parameters), not failed v18/v19weights. Expanded v16main
train data;96main examples balanced32/style. Add24cached changed contexts balanced
8/style each update; both arms execute identical extra forwards for matched dropout
and sample RNGstreams, only teacher arm adds pitchKL. No generated source-target
recovery CE, unlikelihood or hard-loop protection in these training/evaluation paths.

Keep classical frozen-parent pitchKL4,T2,48rehearsal samples24/domain, old classical
TRAINONLYcontexts.312updates=3×104,AdamW0.0001,decay0.01,clip1. Per run9,984main
presentations/style,14,976classical rehearsal and7,488generated-context presentations
with replacement.288cached contexts are reused, not thousands of additional songs.
Teacher only runs offline; student inference parameters/inputs remain unchanged.

Strictly check cache SHA256, source indices/style, uniqueness, dimensions, finite
logits, generated last pitches, reconstructed rhythm/interval features and unchanged
prefixes. No future target can change teacher context construction. Teacher cache
checks precede training. Cache weights/source music remain in ignored directories.

## Evaluation and release boundary

Same exact validation/test files; classical piano ANDquartet validation NLLanchors
(+1e-6) and macro-style NLLselection, including epoch0fallback. Save selected and last
states separately. Frozen test6,553has already been inspected, not a fresh benchmark.
Compare all seeds, next-pitch accuracy, repeat/change errors and the SAME8prompts×24
fully self-fed events. Evaluate RAWmodel choices without `note_loop_guard`; the
previous decoding cap must not conceal a trained model loop. No listening or minimum
Mac end-to-end latency certification. No installer until broader training/validation
work is ready, per user instruction. Passing one metric does not establish readiness.

Scripts: `cache-generated-teacher.py`, `train-generated-teacher.py`,
`merge-generated-teacher.py`. Cache in ignored
`training/data/generated-teacher-personal-v20`, runs in
`training/runs/generated-teacher-personal-v20/seed-{42,43,44}`.

## Additional train-label diagnostic

Among the288changed training contexts,90end in>=2identical pitches. The initial
small student chooses to repeat in87, the teacher in53 (classical10vs7of10;
pop53vs32of54; traditional24vs14of26). Thus the teacher supplies some departures
from entrenched repetition while still allowing many repeats; it does not impose
a blanket repeat ban. These are teacher/student choices on changed TRAINcontexts,
not measured correctness against a unique future note or a claim that fewer repeats
are better music. See `reports/generated-teacher-label-audit-v20.json`.

## Completed results

All six runs completed before the environment disconnect. Selected epochs3/3/1in both arms.

| Selected arm | Macro pitch accuracy | Self-fed same-pitch rate |
| --- | --- | --- |
| control | 33.856% | 24.457% |
| teacher | 34.208% | 16.667% |

These are partial descriptive gains, not musical-quality certification. Seed44teacher regresses versus control. All three teacher models STILLemit24consecutive pitch77notes on pop:428. No loop guard was used. The source test has been repeatedly inspected. Only288three-step changed contexts were labeled, with source rhythm retained. All190Python tests passed. No installer or app update; research weights remain local and noncommercial. Full report: `reports/generated-teacher-personal-v20-evaluation.json`.
