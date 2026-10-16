#!/bin/bash
set -euo pipefail
source_root="$(cd "$(dirname "$0")" && pwd)"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "更新未完成，请保留上面的错误信息。"; fi; read -r -p "按回车关闭此窗口…"; exit "$result"' EXIT
printf '%s\n' '请先关闭 Midi Studio。接下来选择你之前成功构建桌面版的原项目文件夹。' '这次只更新界面代码，备份原文件，保留已下载的 JUCE、音源和工程。'
target_root="$(osascript -e 'POSIX path of (choose folder with prompt "请选择之前的 midi-predictor 项目文件夹（里面有 desktop 文件夹和构建桌面版.command）")')"
target_root="${target_root%/}"
if [[ ! -f "$target_root/desktop/build-mac.sh" || ! -d "$target_root/desktop/.deps/JUCE/.git" ]]; then
  echo '选中的不是已经构建过桌面版的项目文件夹；没有修改任何文件。请重新打开脚本并选择原来的项目。' >&2
  exit 1
fi
if [[ "$source_root" != "$target_root" ]]; then
  backup="$target_root/desktop/.update-backups/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$backup"
  cp "$target_root/desktop/src/Main.cpp" "$backup/Main.cpp"
  cp "$target_root/desktop/CMakeLists.txt" "$backup/CMakeLists.txt"
  if [[ -f "$target_root/desktop/src/Text.h" ]]; then cp "$target_root/desktop/src/Text.h" "$backup/Text.h"; fi
  cp "$source_root/desktop/src/Main.cpp" "$target_root/desktop/src/Main.cpp"
  cp "$source_root/desktop/src/Text.h" "$target_root/desktop/src/Text.h"
  python3 - "$target_root/desktop/CMakeLists.txt" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text(encoding='utf-8')
s = s.replace('project(MidiStudioDesktop VERSION 0.1.0 LANGUAGES CXX)', 'project(MidiStudioDesktop VERSION 0.1.0 LANGUAGES C CXX)')
p.write_text(s, encoding='utf-8')
PY
  printf '原文件已备份到：%s\n' "$backup"
fi
bash "$target_root/desktop/build-mac.sh"
