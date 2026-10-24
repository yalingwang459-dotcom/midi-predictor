# Verified-teacher pitch distillation pilot — 2026-10-24

Actual offline teacher inference and matched student training completed. Personal,
noncommercial mixed-source research only. No app replacement, installer or new raw
source download. Corpus scope/rights remain those of v11/v12. Teacher model-card
Apache2.0notice is not blanket commercial clearance for underlying compositions or
for this mixed NC-SA student experiment. Raw soft targets and checkpoints stay ignored.

## Verified teacher and paired preflight

Use the already cached SkyTNT `skytnt/midi-model-tv2o-medium`, revision
0f8f265d4330f4e46527ac2313200254c5757f5f, weight SHA256
82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83,
467,701,064bytes. Existing engine verifies the exact weight/config hashes and loads
strictly; no random substitute. Attribution: SkyTNT/midi-model and its model card;
vendored code retains Apache2.0license. Teacher pretraining datasets include LAMD,
MonsterMIDIand SymphonyNet; overlap with research validation music is unknown.

Freeze validation64targets/repertoire and train384/repertoire before teacher inference,
using round-robin composition groups and fixed source-position hashes. No test indices
are queried/cached for teacher targets. Skip30validation and570train contexts that
cannot be represented safely by teacher encoding constraints. Student comparison uses
exactly the same eligible192validation targets, not its full-test score.

| Paired validation pilot,64targets each | Teacher | Current seed42student |
| --- | ---: | ---: |
|Classical|46.875%|23.438%|
|Pop|39.063%|14.063%|
|Traditional|54.688%|40.625%|
|Equal-style mean|46.875%|26.042%|

Predeclared preflight criterion: teacher macro accuracy higher, with no repertoire
below the fixed seed42student. It passes. This proves neither listening superiority
nor unseen-work generalization: it is a small reused validation comparison and teacher
pretraining overlap cannot be ruled out. Do not compare46.875%on this subset directly
to33%student accuracy on the full held-out test.

## Causal, one-event teacher protocol

Encode ONLYobserved context events, known meter and observed phase. Shift the window
origin to preserve its known bar phase. The teacher uses16ticks/quarter versus the
student24; if conversion creates observed-note overlap, reject rather than clip.
The actual future onset/pitch/duration is never input. Known meter maps numerator-1
and log2(denominator)-1to the teacher vocabulary. Tempo120and piano program0are fixed
protocol settings consistent across repertoires, not inferred future information.

Teacher prefill batches group EXACTcontext length; no unmasked padding. Force the
next event to note and greedily choose its own time1/time2within past-end plus0..2quarter
rest; track1/channel0fixed. Extract all128pitch logits at that point. No chord, scale,
repetition policy or known source target onset guides the distribution. These are
conditional on the teacher's selected onset, not a true marginal over every onset.
No phrase is generated then truncated, and no velocity/duration planning is distilled.

Cache1,152TRAINdistributions only after preflight. Train/validation NPZhashes, source
dataset hash and frozen row indices are recorded. Student training checks indices,
range/uniqueness,128logit shape and finiteness. Actual target-cache hashes in all6run
reports match the final cache proof; current script verifies the cache hash before use.
No teacher weights load during student training or at student inference.

Mean teacher CPUbatch-amortized validation time71.79ms/row is OFFLINEthroughput,
not a per-request latency distribution, not full-event decoding, and not a Mac/<500ms
certification. Teacher is roughly234Mparameters; the student remains450,607parameters.

## Student training

Warm-start each seed42/43/44from its corresponding v13exposure0.25selected weights.
Same frozen v12train/validation/test and main style-balanced96batch. Add separate
teacher-target48batch(16per repertoire), sampled with replacement from the1,152cache
rows, with independent RNG. Both arms execute the extra forward for matched dropout
consumption. Compare KLcoefficient0and0.5with identical seeds/architecture/budgets.

Gather student's interval255scores into absolute128pitch order using the last observed
pitch. Loss = original four-field next-note cross-entropies plus coefficient times
T²KL(teacher/T || student/T), temperature2. Teacher targets are detached. No teacher
validation cache enters gradients. This is compression of a one-step pitch distribution,
not transfer of the entire teacher's musical planning or arrangement ability.

Three epochs per arm,lr0.0001,AdamW,batch96main+48teacher,clip1,1thread per seed,
312updates/arm,14,976teacher-target presentations (not new compositions). Preserve
classical-piano/quartet VALIDATIONNLLanchors and choose by VALIDATIONmacro-styleNLL;
epoch0is a valid fallback. All6runs retained; test never selects a weight or seed.
Old behavior/distance heads are unused and not certified after shared encoder updates.

```sh
python scripts/cache-note-teacher.py --data training/data/cross-style-replay-personal-v12 --out training/data/teacher-distill-personal-v14 --config training/runs/midi-model-verified/config.json --weights training/runs/midi-model-verified/model.safetensors --student training/runs/exposure-personal-v13/seed-42/42-0.25.pt
# Run independently for42/43/44and matching v13weights:
python scripts/train-note-distillation.py --data training/data/cross-style-replay-personal-v12 --cache training/data/teacher-distill-personal-v14 --out training/runs/teacher-distill-personal-v14/seed-42 --init training/runs/exposure-personal-v13/seed-42/42-0.25.pt --seed 42
python scripts/merge-distillation-runs.py training/runs/teacher-distill-personal-v14 training/data/cross-style-replay-personal-v12 training/data/teacher-distill-personal-v14 training/reports/exposure-personal-v13-evaluation.json training/reports/teacher-distill-personal-v14-evaluation.json
```

## Completed results and decision

Same6,553test targets,3seed mean, selected weights:

| Repertoire | Ordinary matched continuation | TeacherKL0.5 |
| --- | ---: | ---: |
|Classical|32.83%|32.89%|
|Pop|27.46%|28.00%|
|Traditional|38.29%|38.81%|
|Equal-style mean|32.859%|33.236%|

The starting v13mean is32.752%. Gains are modest, about0.377percentage points versus
ordinary continuation. No significance or general music-quality claim. Ordinary arms
select epochs0/0/1; teacher arms select0/3/3. All actually train3epochs. Unselected final
states are reported separately (33.127%control,33.532%distilled) and are not promoted
by their test score.

Fixed generated same-pitch rate is25.00%control and20.83%distilled, but the INITIAL
v13rate is also20.83%. Thus this is not evidence of reduced repetition from the warm
start. All3distilled selected variants still repeat77on pop:428; other prompts retain
short loops or persistent scale runs. No listening or musical-quality gate passes.
No app weights are replaced. No end-to-end minimum-Maclatency or commercial clearance.

Artifacts: `reports/teacher-preflight-personal-v14.json` and
`reports/teacher-distill-personal-v14-evaluation.json`, with exact hashes, all seeds,
selected/unselected feedback and paired validation details. Code tests verify future
pitch/time isolation, meter/phase mapping, no unmasked teacher padding, safe quantization,
interval-to-absolute mapping, KLgradient flow and detached teacher targets.157code tests
pass; these are implementation checks, not music-quality evidence.
