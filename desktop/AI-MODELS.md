# Desktop AI model status — 2026-10-19

The user has **no best.pt**. Do not send the user back to checkpoint selection or
restart small-model training to disguise this. The old music-event Transformer
adapter remains an experimental baseline, not the default user setup.

## Candidate: Aria medium gen

- Official source: https://github.com/EleutherAI/aria
- Inspected revision: `c2f67bc90b49335543c0249fe00fb84a9337faf8`.
- Confirmed official weights: `model-gen.safetensors` in
  https://huggingface.co/loubb/aria-medium-base . The separate `aria-medium-gen`
  repository returned 401 on 2026-10-19; it is not the download source.
- Pinned model revision: `5a1ef36c5007ee10fbe57d61d96725a7244bd2b2`.
- Confirmed size: 2,634,170,640 bytes (about 2.63 GB).
- Confirmed LFS SHA256: `5e6b07ee2680f0044deea30da613d89b12e3e30d012d1812b388d6b8d8306c90`.
- Both the pinned model card and API declare Apache-2.0, public/non-gated.
- The pinned model card explicitly links its generation model to this file.
- The official README's **License and Attribution** explicitly states that models
  and MIDI tooling are Apache-2.0; the code LICENSE is Apache-2.0 too.
- The official README provides an Apple Silicon MLX implementation and real-time
  demo. It also says that training is primarily expressive solo piano and that
  single-track input works best. This is **not** proof of multitrack arrangement
  quality, of our bridge's compatibility, or of latency on this user's M4.
- `training/aria_backend.py` implements a resident MLX adapter, strict parameter
  loading, measured prompt-time alignment, unchanged source score, explicit
  requested-region cropping, and rejection of malformed or overlapping output.
- The installer pins aria and ariautils, resolves an immutable official model
  revision, requires SHA256 file metadata and verifies actual bytes. It does not
  download a corpus, train, use OpenAI, or use Ollama.

**Verification update:** the fixed official Aria weights were downloaded and
SHA256-verified. Strict Torch loading and real CPU generation passed in cloud
validation. The user supplied actual Mac MLX health responses showing the same
hash and native connection. After the cache-bound call-contract fix, the user
reported the basic continuation function working. No measured M4 latency or
independent listening-quality assessment is inferred from that report.

## Multitrack backend 0.3: SkyTNT MIDI-Model

- Official source: https://github.com/SkyTNT/midi-model ; fixed source revision
  `f504d5cb58f769ab0f2909c679238f6621034573`.
- Public non-gated weights: https://huggingface.co/skytnt/midi-model-tv2o-medium .
  Fixed revision `0f8f265d4330f4e46527ac2313200254c5757f5f`.
- Official source LICENSE and fixed model card declare Apache-2.0. Vendored code
  includes LICENSE/NOTICE; only its tokenizer import was made package-relative.
- `model.safetensors`: 467,701,064 bytes; SHA256
  `82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83`.
- `config.json` SHA256:
  `1f393e1e8c630ddc81a976348ee246549d613f0a117dc0622eed49918dfcb511`.
- 233,842,688 actual parameters loaded with strict=True. Real CPU generation
  produced separate guitar, bass and strings from an original melody.
- This is a multitrack MIDI model, separate from Aria. It is not instruction-tuned
  and this integration does not claim calibrated style recognition/control.

### What the current accompaniment method does

The original selected melody is injected into the model context in chronological
order. Between observed melody onsets the model predicts new note events under
requested-instrument, time, pitch-range, non-overlap and coverage constraints.
Pitch, duration and velocity choices use pretrained logits. There is no hardcoded
chord progression, fixed accompaniment library or random fallback. This method
is **constrained autoregressive decoding**, not native bidirectional infilling:
future melody is only seen when injected, and unselected existing tracks are
preserved but are not model conditions. This limits arrangement coherence.

Requests cover 1/2/4 bars of 4/4, up to four new instruments and 256 generated
notes; invalid/empty/missing parts reject the whole draft. Model timing is
quantized to 1/16 of a quarter-note beat; original project notes are unchanged.
The native UI currently offers guitar, bass, strings and optional synthesized
GM percussion. Existing playback sources are reused; this is not a soundfont
quality update.

On Apple Silicon the second model uses PyTorch MPS when available; CPU is the
explicitly reported fallback device. Aria keeps MLX. No M4 inference time or
listening result for the multitrack backend is claimed yet. The local 0.3 service
loads both genuine models, then takes over only the port listener positively
identified as training.desktop_service. Startup reuses the installed Aria cache
and first downloads about 468 MB for the additional model; no training runs.

## Multitrack candidate considered: GETMusic

Official source: https://github.com/microsoft/muzic/tree/main/getmusic . Its
README documents conditional lead/bass/drums/guitar/piano/strings generation,
but its example environment uses an old CUDA PyTorch stack. No M4 implementation
or compatible weights were validated here. It is not shipped as a working
multitrack backend, and no timing from its GPU demo is presented as M4 timing.

## Acceptance gates

1. Actual immutable weight download, checksum and complete parameter loading.
2. Native app request reaches that loaded model and displays its real hash.
3. Same prompt and sound source produce reference and generated MIDI/WAV for
   listening; preserve originals and support preview, accept/cancel and undo.
4. Measure cold startup, warm prefill, first-note and phrase completion on M4.
5. Only expand scope to multiple instruments after choosing and validating a
   genuinely multitrack music model. Do not infer ability from a dropdown label.
