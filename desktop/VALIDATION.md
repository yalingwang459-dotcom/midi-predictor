# Native foundation validation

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
