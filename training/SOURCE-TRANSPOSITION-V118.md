# TRAIN-source transposition augmentation v118

## Result

Four fixed512update runs completed (2048optimizer updates). **No promotion or musicality improvement established.** Original-register and augmented arms each retain8/60same24failures on the original-key reserved32and96continuations. All60trajectories per arm produce the full96attacks; no ENDhead or early-stop effect obscures the comparison. Persistent cycles are19/60original versus20/60augmented; physical-bound cases25/60versus24/60. Both seeds are retained rather than selecting the small boundary change as success.

The source-fed shifted-key diagnostic shows the original model already keeps the same relative next-pitch decision in98.03–99.64%of these nonzero-shift source contexts, depending on seed/offset. Augmentation changes little and is not consistently better. This does not support “literal source register memorization is the primary cause and a small transposition augmentation fixes it” under this tested protocol. It does not rule out all register effects, interval-pattern memorization, other augmentation ranges/data/representations or longer budgets.

## Distinct question and controlled design

Observed-register v104explicitly left transposition augmentation untested in this current core lineage. v85–86described exact within-source octave/subdivision relationships; they were not this training experiment. Earlier source-path transposition reused source continuations; this trial has no retrieval or runtime source path.

- Both v106expanded final512parents, seeds17/29, original29675parameter core/fourheads. Same data, source identities/splits, input window and causal clock, fixed512updates, fresh AdamW lr.001 decay.01 clip1. Initial source decisions and three archived raw trajectories per seed match before optimization; summed NLLfloat tolerance1e-5.
- Same128original source positions per step (64old+64horn), continuing source stream512..1024. For each exposure a common deterministic random schedule(seed+118000)chooses one of11uniform integer offsets-5..5. Original arm consumes the same schedule but applies0; augmented arm applies the scheduled offset. Every arm has65536exposures, not65536independent works.
- Every TRAINobserved and target pitch lies in36..91, so all11offsets are physically valid for every source position. No crop, wrap, row rejection, chosen target class or pitch-specific repair. Shift all actual past attacks/graces and their genuine next target together; retain silence/padding, roles, durations, waits, adjacent intervals and clocks. Relative pitch target classes are exactly unchanged. Only the observed register feature and physical anchor move consistently. The target moves during training data transformation, never becomes an inference input.
- This is a uniform transposition of the same causal source sample, **not new independent compositions or new quality labels**. Original source data remain unchanged. Original concert-pitch conventions and ambiguous-source exclusions remain intact; a synthetic augmentation is not silently replacing an instrument's original source transposition. Instrument tessitura/perceived style need not be invariant across all shifts.
- Ordinary inference is unchanged rawargmax with only original physical MIDIbounds. No ENDclassifier, forced motion, repetition ban, target-prior correction, reranking, stochastic retry or source-fragment retrieval. Architecture and local inference size remain29675parameters; full-request MacBook500mslatency was not certified.

## Every fixed final

| Seed/arm | Old source pitch top1 | Old96same24 | Old96cycles | Reserved source top1 | Reserved96same24 | Reserved96cycles | Reserved96bounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17/original | 25.10% | 1/21 | 5/21 | 29.53% | 4/30 | 6/30 | 5/30 |
| 17/transposed | 25.04% | 1/21 | 5/21 | 29.63% | 4/30 | 6/30 | 5/30 |
| 29/original | 26.00% | 1/21 | 6/21 | 29.48% | 4/30 | 13/30 | 20/30 |
| 29/transposed | 26.00% | 1/21 | 6/21 | 29.53% | 4/30 | 14/30 | 19/30 |

The original two-work21prefix-per-seed set and v112six-work30prefix set are reused regression, not untouched approval. Original-key32and96event traces, every failure and all checkpoint/optimizer/RNGstates are preserved. Persistent cycles span at least24attacks at periods2–8and may overlap same24; not a universal ban on valid musical motifs. All cases complete96and no UNKNOWNstops occur. Slight source top1 changes are not aesthetic scores.

## Shifted heldout-source next-note diagnostic

Offsets-12,-5,0,+5,+12were fixed in a separate evaluation protocol before any shifted-model evaluation; all1927reserved source rows and all four models are reported. Absolute target/register/anchor shift together; true relative pitch/duration/role/wait targets stay the same. No shifted heldout copy enters training. Offset0reproduces source pitch accuracy exactly. This is source-fed next-note agreement/equivariance, **not raw transposed32/96rollout musicality**. Derived shifts are not additional independent validation pieces or authentic published arrangements.

| Seed/arm | Semitone shift | Shifted source pitch top1 | Same relative mode as original-key input |
|---|---:|---:|---:|
| 17/original | -12 | 29.42% | 98.39% |
| 17/original | -5 | 29.48% | 99.38% |
| 17/original | +0 | 29.53% | 100.00% |
| 17/original | +5 | 29.48% | 99.12% |
| 17/original | +12 | 29.37% | 98.03% |
| 17/transposed | -12 | 29.48% | 98.70% |
| 17/transposed | -5 | 29.58% | 99.58% |
| 17/transposed | +0 | 29.63% | 100.00% |
| 17/transposed | +5 | 29.53% | 98.70% |
| 17/transposed | +12 | 29.37% | 97.66% |
| 29/original | -12 | 29.48% | 99.22% |
| 29/original | -5 | 29.37% | 99.64% |
| 29/original | +0 | 29.48% | 100.00% |
| 29/original | +5 | 29.53% | 99.48% |
| 29/original | +12 | 29.58% | 99.22% |
| 29/transposed | -12 | 29.48% | 99.38% |
| 29/transposed | -5 | 29.37% | 99.74% |
| 29/transposed | +0 | 29.53% | 100.00% |
| 29/transposed | +5 | 29.58% | 99.43% |
| 29/transposed | +12 | 29.58% | 99.12% |

## Source repeats retained

The source-only profile recorded before training counts actual next-note exits for each observed equal-pitch run. For example, after two equal observed pitches,358/467positions change pitch next; after three,26/109change; after four,51/83change. These are overlapping source positions within a narrow corpus, not universal composition rules. Longest repeated contexts still trace to the legitimate12repeat Kopprasch40ending. No source repetition was relabeled or banned, and source40's actual ending does not authorize a fixed run cap.

## Verification and preservation

461unit tests pass. The training-only transform is checked against a literal shift of actual source tokens/targets, including silence, grace, padding, physical bounds, unchanged relative targets and nonmutation. Independent verification reconstructs shifted register values/anchors for every17400TRAINposition, verifies exact zero-offset identity, every paired source/random offset schedule, applied-offset counts, all512optimizer counters, checkpoint/weight hashes, source metrics and parameter counts.24cold raw96replays plus12direct32replays pass. Independently reconstructing shifted inputs without the augmentation helper reproduces all38540source pitch modes (four models xfive offsets x1927rows).

The first32record schema omitted the derived `same24`boolean although the actual events/stopping were present. That original report and verifier failure log are archived. Only the derived flag from unchanged32event slices was added; all raw/event predictions and model/source selection remain unchanged, and cold native32replay then passes. No test or generation criterion was weakened.

## Next gate

This narrowly tested register augmentation is now another negative/mixed result, not an untested next step. Preserve it without promoting higher source top1 or one fewer boundary case. Do not continue alternating stopping/class-weight tweaks or small register changes while claiming melodic progress. The principal gap remains meaningful continuation/phrase development on limited source material. Next work should audit broader complete-line sources and source-supported development structure/human musical references with whole-work/collection grouping, retaining independent validation and reviewing prior failed objectives before choosing training. Do not invent phrase/harmony labels, relabel legitimate repeats, or present memorized source phrases as novel prediction. Installed Studio and configuration remain unchanged; no installer or background scheduler.
