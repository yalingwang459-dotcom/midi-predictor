# Pitch representation controlled experiment v28

Personal, noncommercial research; no installer or desktop weight replacement.

## Question fixed before training

v25 changed both encoder and pitch representation. Compare predicting absolute MIDI pitch against relative interval using exactly the same attention encoder initialization from v25 for each seed (42, 43, 44). Both pitch heads are newly initialized; neither arm keeps its trained pitch head. Shared input embeddings, encoder, normalization and gap/duration/velocity heads are copied exactly and remain trainable.

Absolute head has 128 logits; relative head has 255 logits but only the same 128 MIDI-valid pitches enter normalization for any context. Additional relative head parameters are an unavoidable representation difference, so this does not isolate parameter count. No output correction, repeat penalty, ban, repeat-triggered sampling, or F5-specific training. This is not a new corpus or a proof of musical quality.

## Preregistered protocol

Original v16 source-disjoint training/validation/test split; three coarse repertoires. Same seeded balanced batches (96, 32 per repertoire), dropout RNG reset after head initialization. Eight epochs, 104 steps per epoch (832 updates, 79,872 sampled rows per arm). AdamW learning rate 1e-4 linearly to 2e-5, weight decay .01, gradient clip 1. Pitch CE plus .25 times each of gap/duration/velocity CE. No transposition augmentation. Select lowest original validation macro pitch NLL, including epoch 0. Log the reset-head baseline test scores, then evaluate the selected and final checkpoints on the same frozen, previously inspected test set. No test values enter optimization or selection. Run the unmodified 24-note fully self-fed F5 prompt after selection. Report all seeds and both selected and final checkpoint metrics; do not choose a decoding policy on test results.

Reusing a warm absolute-trained encoder can favor absolute representation; failure of relative representation here would not rule out independently training a relative model from a common fresh encoder. CPU measurements are not Mac latency certification.

## Results

All six arms selected epoch 8 by validation NLL. Test numbers are equal-weight means across three repertoires, averaged over three seeds, not listener ratings.

| Representation | Macro pitch match | Classical | Pop | Traditional | Known pop:428 maximum touching same-pitch run, seeds 42/43/44 |
|---|---:|---:|---:|---:|---|
| Absolute | 24.790% | 19.243% | 23.033% | 32.093% | 7 / 13 / 8 |
| Relative | 26.875% | 21.094% | 27.313% | 32.217% | 24 / 24 / 24 |

Relative improves exact next-pitch match by 2.085 percentage points over the matched reset-head absolute arm, but every seed collapses to one repeated pitch in the known prompt: MIDI 75 for seed 42 and MIDI 77 for seeds 43/44. Moving the loop to another pitch is a failure. This does not establish that relative representation alone causes loops or that an absolute head resolves them.

Multi-prompt timed checks cover the same eight previously fixed works per seed, with full generated pitch, onset, duration and velocity recorded. Absolute models also generate 24 touching identical notes on other works (e.g. quartet:8437280, all three seeds). Relative models sometimes avoid identical-note runs but alternate notes or keep ascending instead; for example seed 42 folk:47 starts 83,85,87,89,91,93,95,97,99,101,103,105. A same-pitch statistic of 1 is therefore not a musicality pass.

Both arms remain below the existing v20 reference macro test pitch match of 34.208%; resetting a head and doing limited continuation is not equivalent to the reference's full training history. No candidate is promoted, integrated into the desktop application, or packaged. The comparison separates representation effects under this warm-start/budget protocol; it does not solve free-running melody quality.

232 Python tests passed, including relative-head MIDI validity, exact legal-logit preservation, shared-state equality and gradients through the encoder. Tests verify implementation, not musical quality. Full results: `training/reports/pitch-representation-personal-v28-evaluation.json`; initialization fingerprints: `training/reports/pitch-representation-initialization-v28.json`. Weight files remain ignored under `training/runs/pitch-representation-personal-v28`.
