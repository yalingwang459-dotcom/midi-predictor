# Replace the predictor rather than patch its choices — 2026-10-25

User rejected repetition thresholds/output corrections as a solution. This experiment
restarts prediction-model learning. Personal noncommercial mixed-source research only;
same DCML NC-SA/POP song-right/music21encoding limits apply. No installer/app update.

## Train-only input/target audit

Current22,249TRAINexamples produce19,571distinct observed feature tensors.97input
groups have multiple actual future pitch labels,266examples in those groups. This
can reflect legitimate alternative continuations, not necessarily annotation errors.
Repeated-pitch targets are16.414%of training examples. Max target rest48ticks,
duration96ticks. No test target is used for training/model choice. Details:
`reports/fresh-model-input-audit-v25.json`. This audit does not identify the unique
cause of the known F5loop and does not justify injecting its correct target into data.

## Independent predictor families

Train two families across seeds42/43/44on the SAMEunchanged v16train/validation/test
rosters. Reuse only each seed's v20input embeddings/timing projection for efficient
initialization. The OLDencoder and ALLoutput heads/scores are discarded. Both families
learn new encoders and absolute128pitch classifiers; every parameter is trainable.
No frozen-output branch, calibration/repeat head, residual old-score correction,
repeat unlikelihood, teacher KL, auxiliary loop target, repetition count input,
rule mask, three/four-note trigger or probability sampling.

- GRUcontrol: two layers,80hidden units,249,890total parameters.
- Past-context attention: two TransformerEncoder layers,80dimensions,4heads,
  feedforward240,302,050total parameters.

Identical pretrained80dimensional note embeddings and observed meter/phase projection
plus fixed sinusoidal observed EVENTposition encoding. Each example contains only
already observed notes. Attention may mix all those past tokens, with padding masked,
never the actual future target. The last valid observed position summarizes context.
This is not whole-song teacher forcing or future-note attention. Encoder/output weights
are newly initialized; differing architecture sizes imply different random initialization
and dropout masks, not an exact neuron-matched ablation. Three seeds reduce variation.

The pitch head learns ABSOLUTEMIDI0–127directly. It is reindexed to255relative offsets
only for existing evaluation compatibility, with MIDIinvalid scores masked. This is
an exact one-to-one index mapping, no correction to predictions or ban on repetitions.
Rest/duration/velocity heads remain independent. Model size counts do not establish
Mac speed or RAM compliance; no actual Mac benchmark is performed.

## Fixed training and selection

24epochs×104updates=2,496updates/model,96main examples32/style with replacement,
239,616presentations total79,872/style. Same independent sampler seeds across families;
actual dropout dimensions differ. AdamWlr0.0003cosine to0.00003,weight decay0.01,clip1.
Loss next-pitch CE +0.25×sum(rest,duration,velocity CE). No conditional-repeat replay
pool is used. Same natural labels within repertoire; no artificial long F5training rows.

Select each new family's best epoch by minimum macro-style VALIDATIONpitch NLL.
Unlike warm-start continuation experiments, an old checkpoint cannot be loaded into
this unrelated architecture as epoch0. Save random initial state separately if needed,
but it is not a deployable fallback. Compare selected new models to the old v20reference
and its strict classical validation-retention gates SEPARATELY. A newly selected model
need not qualify to replace the old one. No gate is relaxed and no model is chosen by
its test/F5outcome. Both best and last states are recorded.

Evaluate6,553previously inspected test targets, repeated-context mistakes, and the same
8source prompts×24fully self-fed events. Plain highest-score next note, normal MIDI/
time validity bounds only. No sampling, loop guard, repetition penalty or corrective
output policy. The fixed F5case is an engineering regression already seen, NOTa fresh
held-out performance guarantee. Source data are coarse classical/pop/traditional,
not verified jazz/R&Bcoverage or complete world styles. No listening certification.

Train using `scripts/train-fresh-note-model.py --seed 42 --architecture attention`
(and matching other seeds/GRU). Checkpoints remain under ignored personal runs.
Code tests verify causal padding, MIDIindex mapping, input-only transfer, full encoder/
head gradient flow and invalid-input rejection; those tests do not certify musicality.

## Completed independent-model results

All six24epoch runs completed. Selected epochs GRU23/24/22; attention23/24/22.
Mean test next-pitch accuracy GRU27.799%, attention29.575%, versus v20reference34.208%.
All six new selected models fail the separate old-parent classical validation-retention
comparison. This is NOTa deployable replacement despite changing the F5behavior.
Pitch-sequence same-note rates across fixed feedback prompts are75.362%(GRU),
29.891%(attention), versus16.667%reference; not an overall repetition improvement.

Complete raw event/timing audit on the original fixed F5prompt:

| Model | Seed42longest touching same-pitch run | Seed43 | Seed44 |
| --- | --- | --- | --- |
| Old v20reference | 24 | 24 | 24 |
| New GRU | 21 | 15 | 1 |
| New past-context attention | 8 | 6 | 9 |

GRUseed44has a pitch-sequence repeat of12but those events have rests, so its actual
touching-run value is1. Time-adjacent and pitch-sequence statistics are explicitly
separated. New attention changes the failure by LEARNEDmodel predictions, not a
cap, F5mask, probability sampling or old-score correction. Nevertheless it has long
repeats/alternating motifs and lower general matching; do not call it a solved music
predictor or choose it solely for the known F5case. All matrices, source hashes,
selected/last outcomes and generated events are in
`reports/fresh-note-personal-v25-evaluation.json`.

## Full pretrained native reference, separately measured

As a capability reference, use the same verified SkyTNT233Mmodel in its own native
16tick event representation, raw greedy decoding of one complete note at a time.
No compact student, added pitch rule, cap, heuristic harmony or sampling. The initial
pitch is checked against the existing context-only raw teacher protocol. Seven of
8fixed prompts are representable; mozart:K333-3is explicitly rejected because16tick
conversion overlaps observed notes, not repaired or replaced. Longer full-model
contexts can exceed the compact64note window in some prompts; this is a reference,
not an architecture-isolated equal-budget benchmark.

On pop:428it emits E5,D5,C5,A4,C5,A4,..., with longest same-pitch run1. It still
repeats the C5/A4two-note pattern (three-interval pattern-repeat rate80.952%). Thus
avoiding F5does NOTestablish musical recovery. Separate event-type diagnostics
found raw valid-event argmax was note at all24steps, maximum EOSprobability0.01003%;
forcing a note instead of EOSis not supported as the cause of this particular cycle.
No new early-stop threshold or EOSpolicy was introduced.

Linux CPU2thread full-model event median220.16ms/P95467.28ms during concurrent
research jobs. Process peak RSS1,929.25MiB includes the loaded research corpus/model
load and is not a product steady-state memory or minimum-Mac certification. These
measurements exclude app/network/audio rendering and do not certify end-to-end500ms
or any Mac hardware. No user app change. Reports:
`reports/native-reference-personal-v25.json`, `reports/native-event-end-audit-v25.json`.
224Python tests pass across the combined v25/v26work; no listening certification.
