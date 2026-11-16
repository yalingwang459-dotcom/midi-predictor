# v192: causal future pitch and onset-span supervision pilot

2026-11-16. User requested actual training quickly after repeated same-note,
two-note alternation and mechanical scalar continuation in Studio. No Studio
update or runtime pitch correction was made.

512 real AdamW updates completed: seeds 17 and 29, ordinary continuation versus
training-only future auxiliary loss, 128 updates each, 64 source queries/update.
Both arms start from the corresponding v191 control step2304 weights, identical
auxiliary architecture and source queries, and a fresh AdamW at 0.0003. This is a
bounded replication/extension of v113 multi-horizon pitch supervision on the
current v191 causal representation; not a claim of a new established remedy.

Targets at 2/4/8 genuine future attacks supervise relative pitch and log onset
span. No future values enter a prediction query; source order, known-current
duration masking, and whole-work development exclusions remain intact. No
fabricated successor labels for generated histories. Auxiliary heads are stripped
at inference; the 29,400-parameter core remains unchanged in size. Exported core
and auxiliary-model next-note logits agree exactly. All 42 initial parent query
comparisons, four new causal/gradient tests and 672 total regression tests passed.

The same four TRAIN works remain the data limitation. Grieg Op5 development has
119 pitch queries and historical TRAIN exposure in older research; this is not
an untouched final test, a broad style evaluation or a listening acceptance.

## Fixed final-checkpoint results

| Measure | Ordinary continuation | Future auxiliary |
| --- | ---: | ---: |
| Raw 48-note probes | 56 | 56 |
| Complete 48 notes | 55 | 55 |
| Paired complete probes | 55 | 55 |
| At least 8 alternating A/B notes, paired complete | 14 | 9 |
| At least 8 identical notes, paired complete | 0 | 0 |
| At least 8 equal nonzero pitch intervals | 1 | 2 |
| At least 12 moves all in one direction | 1 | 3 |
| Development mean pitch exact accuracy | 16.39% | 16.39% |
| Development duration accuracy, covered categories | 42.02% | 42.02% |
| Development onset accuracy, covered categories | 43.53% | 43.53% |

Six paired A/B loops disappear, one new A/B loop appears, eight remain. Two new
long monotonic cases appear. Both arms also retain one raw pitch-range failure.
Original parent probes had 11 A/B flags in all 56 cases; ordinary continuation
has 15 and auxiliary has 10 in all cases. Thus the comparison with a worsening
ordinary continuation must not be advertised as a large improvement over the
already installed parent.

These flags are failure screens, not universal musical prohibitions. Legitimate
repeats, trills and scales exist. Smaller loop counts do not certify phrase
structure, good rhythm, harmonic fit, or listening quality. **Not promoted.**

## Recovery

`training/research-archives/causal-phrase-v192/final-checkpoints.tar.gz` retains
all four complete final model/optimizer states plus four stripped safetensors
inference exports and entry SHA256 values. The archive and hashes were verified.
Intermediate checkpoints at 32/64/96 updates remain in this workspace. Frozen
protocol, training report, evaluation and all raw 48-note traces are retained.
No raw user MIDI was added to training or published with this experiment.
