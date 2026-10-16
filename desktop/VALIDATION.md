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
