# Feedback isolation, context representation repair, and paired training

## v49 TRAIN-only interventions

Thirty source-hash-selected TRAINcontexts (10/repertoire) were fixed before inference. Source history length32is split8observed+24steps, unchanged meter. All six v46expanded/v48native checkpoints are compared under fully source history, model-pitch/source-timing, source-pitch/model-nonpitch, and full self-feedback. Current source pitch/timing is attached only AFTER prediction in oracle branches. Nonpitch includes duration,gap,velocity; it is not a pure tempo intervention.

Even source timing does not eliminate model-pitch loops: v46pitch-only has4/5/6full24same cases per30contexts across seeds, versus full feedback5/6/6. v48native has5/5/6versus5/6/6. Therefore self-generated nonpitch feedback is not the only mechanism in these cases. Source-pitch branches are privileged interventions, not successful generated music; no musicality/expert next-pitch accuracy is assigned to histories containing generated timing. Only entirely source-history accuracy is defined. These are reused TRAINexamples, not new generalization or universal causal proof. Two regressions check no oracle target is read before its prediction and source/model timing branches agree when timing features coincide.

## v50 preflight, not a trained reward

A proposed source-provenance classifier test required64work groups/style with32stored past notes. It was blocked before inference or fitting: only13classical groups were available (pop364,traditional1164). No head or predictor optimizer update occurred. The unexecuted draft is archived in ignored runs/trajectory-support-v50. Source origin would not have been a musicality label; there is no target-validity or classifier result to claim.

## v51 repair of the actual representation bottleneck

Legacy samples() limits normalized absolute POS to768ticks=32quarter lengths and reserves6quarter lengths while trimming past context, leaving about26quarter lengths of history. Thus a64note encoder does not mean slow quarter-note melodies actually received64past notes. Source collection counts alone hid this distinction. Existing long-rest/navigation/polyphony boundaries also restrict histories; these are kept in this conservative repair.

Direct native note records remove only the absolute token-span restriction. Recover earlier true notes using unique predecessor links from overlapping ALREADYvalidated source contexts within the same source work, backed by original extracted source durations and observed meter/phase. Stop at ambiguous links, unknown/conflicting phase, meter changes, overlaps, unsupported durations/gaps or missing evidence. No pitch editing, jumping across unknown boundaries, synthetic expert labels or generated-prefix/source-future matching. Rebase older notes on the original parent quantization grid and shift all ticks together; original suffix ticks and every target label remain unchanged. Legacy source_context_start metadata keeps the parent anchor; use native note arrays/observed_timing as authoritative. History length/ordinal positions and the former first-boundary interval/gap change intentionally; this is not an isolated test of pure attention memory.

All274106TRAINand34919validation target labels are checked identical to their parent. Original timing suffixes are identical.42859TRAINand5745validation rows gain older valid context. TRAINgroups with64note contexts increase40->487; validation7->70. Classical TRAINgroups with>=32notes increase13->121 and>=64notes0->18; pop32:364->392/64:20->205; traditional32:1164->1188/64:20->264. Original target roster/splits and sealed TEST remain unchanged. Only train/validation source arrays are decoded during reconstruction; sealed-test source arrays are not decoded from the source index. This is a data fidelity/coverage improvement, not proof of improved music.

## v52 completed matched training

All768optimizer updates complete:3paired seeds,128steps/arm, same v46expanded per-seed warm start. Exactly same target-index streams and labels, old/new/style balance, optimizer settings, architecture and budget. Treatment uses recovered new histories; control uses original clipped histories. No new heads, decoder correction, reward or repeat penalties. All six final checkpoint hashes, metadata, immutable protocol and matched target-stream digests verify.283unit tests pass.

Evaluation is the frozen768target source-only validation subset (256/style), both old/recovered input formats, plus full original validation. New source-selected rollout cohort is18extended-history targets (6composition/style), reused across seeds/arms; not54independent works and not the older30prompt cohort.

| Three-seed mean unless stated | Control | Restored-history training |
|---|---:|---:|
| Subset pitchNLL, legacy inputs | 1.955871 | 1.955431 |
| Subset pitchNLL, recovered inputs | 1.955931 | 1.955210 |
| Subset pitch match, legacy inputs | 34.4184% | 34.4184% |
| Subset pitch match, recovered inputs | 34.0278% | 34.0278% |
| Original validation pitchNLL | 2.162711 | 2.162821 |
| Full24same cases on18recovered-input prompts,seeds42/43/44 | 2/3/3 | 2/3/3 |
| Full24same cases on18legacy-input prompts,seeds42/43/44 | 3/4/4 | 3/4/4 |

Training changes probabilities very slightly but does not change exact-match rates or reduce full24same cases relative to the matched control. Comparing3/4/4legacy-input loops to2/3/3recovered-input loops would confound input history and training: control already gets the SAMEchange without treatment training. Do not advertise this as a newly learned loop fix. Some two-pitch counts differ; neither arm establishes listener musicality.128steps is a bounded pilot, not proof that richer history can never help. Keep the corrected data format, but do not promote these weights as the solution or tune repeatedly on this evaluation.

No Studio/installer update or predictor process runs after completion. Research weights/raw data remain ignored; source/reports are retained. Personal noncommercial scope. Next research must directly address stable decisions under self-fed musical histories with a valid target, rather than inventing expert labels or treating provenance/likelihood as musical preference. No such next method is implemented or certified by this report.
