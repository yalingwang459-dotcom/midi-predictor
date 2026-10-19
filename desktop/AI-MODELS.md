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

**Unverified:** model metadata and the pinned card are now reachable. The
weight's official redirect host `us.aws.cdn.hf.co` still returned a proxy 403.
No actual
Aria weights were downloaded in this run. Mac MLX execution, exact checkpoint
key compatibility under strict loading, musical output and latency are untested.
No music-quality improvement or working end-to-end Aria session is claimed.
If strict loading fails, inspect the real checkpoint/model mapping rather than
turning off strictness and retaining random initial parameters.

A network draft adds the observed official artifact host `us.aws.cdn.hf.co` alongside `huggingface.co` and the existing custom domains. It requires
publication to take effect. After access is available, inspect any official
artifact redirect before adding only its necessary host; the launcher explicitly uses the supported HTTP download transport (`HF_HUB_DISABLE_XET=1`), with TLS and SHA256 checks retained; do not use arbitrary
mirrors to bypass the refusal. This cloud setting does not configure the user's
Mac network and does not make MLX executable on Linux.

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
