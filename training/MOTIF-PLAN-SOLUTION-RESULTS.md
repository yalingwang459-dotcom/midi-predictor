# Single-note cycle repair candidate 0.7.0

The previous per-note feedback loop could repeatedly choose its own last output. This candidate changes both the trained representation and decoding: a semi-Markov model learns complete periodic-episode lengths and their exit notes from source melodies. It still exposes exactly one next note per request. Repetitions remain legal, without an after-three rule or a maximum repeat count.

The first mode-duration pilot (v55) failed the non-minimal-duration gate. That failure is retained in its report. v56 explicitly evaluated posterior-duration generation instead; v57 reconstructs the same original duration draw after cache loss, rather than repeatedly resampling survival. This is not a weights-only fix, nor pitch sampling disguised as training. The conditional exit alphabet excludes the continuing motif symbol because continuation is represented inside the duration model.

The frozen regression has 322 contexts, each evaluated with three fixed duration seeds: 966 trajectories, each producing 24 notes. It includes 18 fresh validation compositions and cold starts over all 128 MIDI pitches in two meters. None produced 24 identical pitches or a full 24-note two-pitch alternation. These are repeated evaluations of contexts, not 966 independent compositions. The sealed test music was not used. This result is not a universal guarantee.

The real native HTTP client accepted, saved, undid and redid a single prediction. The 24-step F5 backend trace matches the frozen regression. All 295 Python tests, four native CTest checks, and two package copy/backup/tamper tests passed on Linux. The package preserves existing projects, SDK, virtual environment and research checkpoints; payload hashes are checked before copying. macOS installation and minimum-Mac latency have not been verified on hardware.

Six before/after recordings use the same soundfont and shared gain without composition edits. Human musical-quality approval remains pending. Mixed-source training provenance is documented in weights/MOTIF-SOURCE-NOTES.md; this is a personal research candidate, not a commercially cleared model.

The user's installed Studio has not been modified. The offline preview can be used without updating it. The optional source-update package requires saving and exiting Studio before running 更新单音预测修复.command; it backs up replaced files and builds the native app locally.
