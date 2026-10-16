#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != Darwin ]]; then
  echo '此脚本用于 macOS；Linux 可运行独立核心测试。' >&2
  exit 1
fi
if ! xcrun --find clang++ >/dev/null 2>&1; then
  echo '请先安装 Xcode 或 Apple Command Line Tools，然后重新打开此脚本。' >&2
  exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
  python3 -m venv .tools
  .tools/bin/python -m pip install cmake==3.31.6
  export PATH="$PWD/.tools/bin:$PATH"
fi
revision=51a8a6d7aeae7326956d747737ccf1575e61e209
mkdir -p .deps
if [[ ! -d .deps/JUCE/.git ]]; then
  git clone --depth 1 --branch 8.0.6 https://github.com/juce-framework/JUCE.git .deps/JUCE
fi
if [[ "$(git -C .deps/JUCE rev-parse HEAD)" != "$revision" ]]; then
  echo 'JUCE 版本校验不符；已停止，未覆盖已有文件。' >&2
  exit 1
fi
cmake -S . -B build -DSTUDIO_BUILD_APP=ON -DJUCE_PATH="$PWD/.deps/JUCE" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure
printf '\n构建与测试完成：%s\n' "$PWD/build/MidiStudio_artefacts/Release/Midi Studio.app"
if [[ "${STUDIO_OPEN_APP:-1}" == 1 ]]; then
  open "build/MidiStudio_artefacts/Release/Midi Studio.app"
fi
