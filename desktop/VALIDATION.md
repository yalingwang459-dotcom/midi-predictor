# Native foundation validation

## Multitrack accompaniment 0.3 — 2026-10-19

The user reported the basic Mac Aria continuation working after the 0.2 cache
fix. This release keeps that model and adds a separate multitrack model; it
does not present instrument remapping of Aria as learned arrangement.

Actual pretrained evidence, Linux CPU (four threads):

- Downloaded fixed SkyTNT `model.safetensors` (467,701,064 bytes), verified SHA256
  `82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83`
  and fixed config hash, and strictly loaded all 233,842,688 parameters.
- The production HuggingFace download/cache and checksum function also passed.
- Real one-bar generation returned guitar/bass/strings, without modifying the
  condition. A two-bar HTTP test initially omitted strings; the request now
  constrains last available decoding slots to still-missing requested parts,
  instead of filling missing parts with hand-written notes.
- The subsequent real HTTP 200 test preserved the original 16-note melody and
  generated guitar (13), bass (12), strings (1), drums (38). Generation took
  6,931 ms on this CPU. This is not M4 latency or evidence of good musicality.
- Result JSON/MIDI, model hash and counts are in `desktop/examples`. A standalone
  native renderer read that actual JSON and rendered all five tracks through
  the existing sampled engine to 24-bit stereo WAV; finite non-silent PCM,
  sum-square energy 160.621, peak 0.119509. No soundfont or loudness processing
  was added. This is a preview artifact, not a new GUI WAV-export feature.

Integration checks include original-track preservation, exact requested region
and instrument validation, whole-draft rejection of a malformed later track,
one-step accept/undo/redo, five-track JSON/MIDI program roundtrips and GUI syntax.
Python checks distinguish old piano-only service requests, model routing,
instrument/time validation, constrained decoding coverage and original inputs.
Executed: 21 targeted Python tests, 4 native CTest cases, 5 updater/root-selector
tests and 4 diagnostic-launcher tests passed. GUI syntax was rerun after the
final preview-selection/drag guard change; it is not an interactive Mac test.
Launchers refuse to stop unrelated port listeners; the new service finishes
loading before replacing a positively identified old local model service.

The four added dependency pins have actual macOS arm64 / Python 3.11 wheel
downloads verified. macOS GUI build, PyTorch MPS inference, mixed MLX/MPS device
operation, perceived quality and style control remain unverified here. The
generation method is chronological melody injection with constrained decoding,
not native bidirectional infilling; other original tracks are preserved but
not model conditions. Only 4/4, 1/2/4-bar regions and up to four new parts are
enabled. No corpus download or training was started.

## Aria MLX cache-bound fix — 2026-10-19

The user's real Mac traceback reached pinned upstream
`aria/inference/model_mlx.py:209`, where `max_kv_pos + 1` failed because the
sampler's prefill call omitted the optional argument and propagated None. This
was an upstream sampler/model call-contract mismatch, not a missing checkpoint.

`AriaMLXSamplingModel` now forwards the last real input position as the cache
bound when omitted and converts scalar offsets to Python integers. It delegates
the original model, weight loading, cache allocation and attention; it does not
alter logits, synthesize notes or patch installed upstream packages. Prefill and
one-token decode regressions reproduce the None-bound failure and verify causal
cache results, preserved input and rejected invalid positions. Four launcher
tests cover the bundled adapter backup/update and guarded service restart.

The dedicated `aria-mlx-cache-fix-0.2.zip` contains the adapter and existing
restart launcher. It reuses local weights and installed dependencies, without
GUI rebuilding. These are Linux contract regressions; real Mac MLX generation
must still be rerun after installing the fix. No new listening/latency result is
claimed.

## Inference failure diagnostics — 2026-10-19

The user confirmed a real MLX health response and a native 0.2 connection showing
the verified Aria hash. Actual generation still returned the service's generic
HTTP 500; the underlying exception is not yet known. The service now prints its
real traceback locally and returns its exception type without logging the request
body, environment or weights. A new HTTP regression exercises this failure path;
12 targeted Python cases pass. This does not establish successful Mac inference.

The standalone `ai-diagnostics-0.2.zip` launcher locates an installed project,
checks for its existing weights, backs up and enables tracebacks in older service
code, verifies the module owning port 54329 before terminating it, and restarts
the existing environment with an explicit local checkpoint. It does not install,
download or train. Three launcher tests verify restart/backup, refusal to kill an
unrelated process and refusal to change anything when weights are missing. Mac
shell/MLX execution and the user's actual inference exception remain to diagnose.

## Mac MLX package pin correction — 2026-10-19

The user's actual launcher failed because `mlx==0.26.0` is not published on
PyPI. The pin is now `mlx==0.25.2`, a published version within the fixed Aria
source revision's declared `mlx<=0.26` range. Actual pip downloads of the
macOS 15 arm64 wheels for CPython 3.11, 3.12 and 3.13 succeeded, and each wheel's
metadata reports version 0.25.2 and Requires-Python >=3.9. This verifies package
availability, not execution of MLX or model loading on macOS. Existing users
only need the requirements correction and launcher restart, not a GUI rebuild.

## Incremental updater timestamp regression — 2026-10-19

A user macOS build compiled the new Main.cpp but failed to link
`studio::projectJson(studio::Score const&)`. The release ZIP contained the
implementation, but all its entries had ZipInfo's default 1980 timestamp.
The updater's `copy2` preserved those timestamps, permitting an existing
ProjectIO object to remain stale. A real CMake/compiler/linker fixture reproduced
the undefined-symbol failure with a newly compiled caller and the stale object.

The updater now refreshes copied C++/header/CMake input timestamps, including
in-place updates, so the implementation rebuilds without deleting SDKs or user
files. New archives also store source timestamps rather than the 1980 default.
`python3 scripts/test-desktop-update.py -v` checks backups, preserved user files,
in-place refresh and recovery of the actual failing incremental link. This is
a Linux reproduction; it does not claim a completed macOS link or device test.

An already-extracted update can be recovered by closing the app, running
`touch src/*.cpp src/*.h` in the original project's `desktop` directory and
then running `bash build-mac.sh`. No SDK, weights or project deletion is needed.

2026-10-16; Linux x86_64, GCC 14.2, CMake 3.31.6, fixed JUCE 8.0.6
`51a8a6d7aeae7326956d747737ccf1575e61e209`.

Executed against actual source and bundled MP3 assets:

```sh
cmake -S desktop -B /tmp/midi-native-audio-build \
  -DSTUDIO_BUILD_APP=OFF -DSTUDIO_BUILD_HEADLESS_AUDIO_TESTS=ON \
  -DJUCE_PATH=/tmp/midi-juce-8.0.6
cmake --build /tmp/midi-native-audio-build --parallel 2
ctest --test-dir /tmp/midi-native-audio-build --output-on-failure -V
```

3/3 CTest cases passed:

- `studio_core`: 11 checks for multitrack events, retrigger ordering, non-divisible
  audio block sizes, region boundaries, mute, solo, undo/redo, invalid atomic
  edits, redo invalidation, bad durations and duplicate track IDs.
- `studio_io_and_pcm`: JSON and multitrack MIDI roundtrip, bass GM mapping,
  initial tempo, broken JSON rejection, actual embedded MP3 decoder and sampled
  two-track rendering, finite bounded output and stop silence. The tested
  synthetic score is only an engine fixture, not a model-generated song or
  evidence of musical quality. Rendered sum-square energy: 25.5443.
- `studio_gui_syntax`: actual Main.cpp checked with JUCE headers by the C++
  compiler. This is **syntax only**, not a GUI launch or macOS compilation.

The first direct compiler invocation exposed an ambiguous JUCE string comparison;
it was fixed before the successful CMake build above. No assertions were disabled.

Not verified here: macOS linking, app launch, CoreAudio device playback, M4
latency, long-running dropout behavior, plugin hosting, model integration or
perceived music quality. The macOS workflow and build script are supplied, not
claimed to have completed remotely. No finished/signed/notarized app is released.

## CMake C language scope fix

A first macOS build reported `CMAKE_C_COMPILE_OBJECT` missing after JUCE
configuration. The top-level project enabled only CXX while JUCE enabled C in a
child directory and added C sources to a parent-owned target. A minimal CXX
parent / C child / mixed-source executable reproduced the exact generation
failure with CMake 3.31.6 on Linux. Enabling `LANGUAGES C CXX` at the top level
allowed reconfiguration of the same previously failed build directory, then
compilation and execution of the mixed C/C++ executable. No cache deletion or
SDK re-download was needed. The actual headless build and its three CTest cases
were rerun after the fix; this does not establish completion of macOS app/device
validation.


## UTF-8 UI fix 0.1.1

The user confirmed a macOS app launch, then supplied a screenshot with mojibake
on literal button labels while names read from std::string were correct. UI
literals now use explicit `String::fromUTF8` via `Text.h`, including button
initializers, combo items, status messages and dialog titles. Updated Main.cpp
passed the existing JUCE GUI syntax check. An actual JUCE-core executable
verified the Unicode codepoints for 播放 / 钢琴 and the editing-region label's
UTF-8 roundtrip. Mac glyph rendering and GUI interaction remain to be checked on
the user's machine. The updater shell was syntax checked; native AppleScript
folder selection cannot be executed in this Linux environment.

## Native AI bridge 0.2 — 2026-10-19

Executed on Linux with GCC 14.2, JUCE 8.0.6 and Python 3.12:

- 4/4 CTest cases: existing core/PCM checks plus suggestion application that
  preserves source/other tracks, acceptance/undo, wrong-region rejection, actual
  background native HTTP transport and UI callback (local protocol fixture),
  and updated Main.cpp GUI syntax.
- 9/9 targeted Python tests: real input token mapping and immutable conditions,
  absolute output offsets, wrong-track/overlap rejection, context limits, actual
  loopback HTTP/error/origin handling, refusal of an untrained checkpoint,
  selected-track grammar with a deterministic protocol model, and Aria region
  extraction/explicit solo context. Fixtures test mechanics, not learned music.
- Both Mac launcher/updater shells pass bash syntax checking. AppleScript folder
  selection and Mac pip/MLX installation were not executed on Linux.

No previous trained weights exist in the current cloud checkout, and the user
confirmed they have no best.pt either. No training was started. Official Aria
source/docs were inspected; actual weights were blocked by HuggingFace 403.
Therefore real Aria generation, strict checkpoint key compatibility, Mac
performance and subjective quality remain **unverified**, not passed.
See AI-MODELS.md for sources, license evidence and remaining gates.

## Official Aria download-source correction — 2026-10-19

After the model-site rule became available, `loubb/aria-medium-gen` returned 401.
The public, non-gated `loubb/aria-medium-base` API and pinned model card identify
`model-gen.safetensors` as the generation-tuned artifact. Metadata inspected at
revision `5a1ef36c5007ee10fbe57d61d96725a7244bd2b2`: 2,634,170,640 bytes;
LFS SHA256 `5e6b07ee2680f0044deea30da613d89b12e3e30d012d1812b388d6b8d8306c90`;
Apache-2.0. Downloader pins that exact repo/file/revision/size/hash and refuses
changed metadata or bytes. Manually supplied Aria weights must match that hash.

A non-following official HEAD response identified a 302 to `us.aws.cdn.hf.co`.
The actual artifact request still returned proxy 403. That exact host was added
to the existing network draft; publishing is still required. No mirrors, disabled
TLS checks or authentication bypass were used. No actual model weights were
transferred, and actual MLX inference / Mac latency remain unverified.

11 targeted adapter tests passed, including regression checks for canonical
public file selection and metadata changes rejected before download. Downloader
fixtures do not represent a real weight transfer or musical generation.
