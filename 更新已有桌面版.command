#!/bin/bash
set -euo pipefail
source_root="$(cd "$(dirname "$0")" && pwd)"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "更新未完成，请保留上面的错误信息。"; fi; read -r -p "按回车关闭此窗口…"; exit "$result"' EXIT
printf '%s\n' '请先关闭 Midi Studio。会先定位已构建的项目；有多个时再请你选择。' '更新0.3.2按旋律自动配器、采样音源与本地模型服务；备份原文件，保留JUCE、工程和权重，不启动训练。'
target_root="$(python3 - "$source_root" <<'TARGET_PY'
from pathlib import Path
import sys
current=Path(sys.argv[1])
def installed(path):
    return (path/'desktop/build-mac.sh').is_file() and (path/'desktop/.deps/JUCE/.git').is_dir()
if installed(current):
    print(current)
else:
    matches=set()
    for folder in ['Downloads','Documents']:
        try:
            matches.update(path.resolve() for path in (Path.home()/folder).glob('midi-predictor*') if installed(path))
        except OSError:
            continue
    print(next(iter(matches)) if len(matches)==1 else '')
TARGET_PY
)"
if [[ -z "$target_root" ]]; then
  target_root="$(osascript -e 'POSIX path of (choose folder with prompt "请选择之前的原项目文件夹（里面有 desktop 文件夹和构建桌面版.command）")')"
fi
printf '更新项目：%s\n' "$target_root"
target_root="${target_root%/}"
if [[ ! -f "$target_root/desktop/build-mac.sh" || ! -d "$target_root/desktop/.deps/JUCE/.git" ]]; then
  echo '没有找到已构建过的原项目，未修改文件；请重新选择。' >&2
  exit 1
fi
python3 - "$source_root" "$target_root" <<'PY'
from pathlib import Path
import shutil, sys, time
source, target = map(Path, sys.argv[1:])
files = ['desktop/CMakeLists.txt',
 'desktop/build-mac.sh',
 'desktop/src/Main.cpp',
 'desktop/src/Text.h',
 'desktop/src/AIClient.h',
 'desktop/src/AISuggestion.h',
 'desktop/src/ProjectIO.cpp',
 'desktop/src/ProjectIO.h',
 'desktop/src/Score.h',
 'desktop/src/StudioEngine.cpp',
 'desktop/src/StudioEngine.h',
 'desktop/tests/CoreTests.cpp',
 'desktop/tests/IOTests.cpp',
 'desktop/tests/ClientTests.cpp',
 'desktop/tests/client_fixture.py',
 'training/__init__.py',
 'training/desktop_service.py',
 'training/aria_backend.py',
 'training/predict.py',
 'training/model.py',
 'training/tokenizer.py',
 'training/train.py',
 'training/aria-requirements.txt',
 'training/inference-requirements.txt',
 '启动桌面AI.command',
 'training/harmony.py',
 'public/soundfonts/ATTRIBUTION.md',
 'public/soundfonts/manifest.json',
 'public/soundfonts/SALAMANDER-README.txt',
 'public/soundfonts/GeneralUser-GS.sf2',
 'public/soundfonts/GENERALUSER-LICENSE.txt',
 'public/soundfonts/GENERALUSER-SOURCE.json',
 'desktop/vendor/tinysoundfont/tsf.h',
 'desktop/vendor/tinysoundfont/LICENSE',
 'desktop/vendor/tinysoundfont/NOTICE',
 'desktop/TONE-HARMONY.md',
 'training/multitrack_backend.py',
 'training/multitrack-requirements.txt',
 'training/multitrack-inference-requirements.txt',
 '启动多乐器AI.command',
 'desktop/README.md',
 'desktop/AI-MODELS.md',
 'training/vendor/__init__.py',
 'training/vendor/skytnt/__init__.py',
 'training/vendor/skytnt/midi_model.py',
 'training/vendor/skytnt/midi_tokenizer.py',
 'training/vendor/skytnt/LICENSE',
 'training/vendor/skytnt/NOTICE',
 'training/melody_arranger.py',
 'desktop/AUTO-ARRANGE.md', 'training/next_note.py', '启动音符补全AI.command', 'desktop/NEXT-NOTE.md','desktop/src/NextNoteSuggestion.h','training/interval_note_model.py','training/interval_note_backend.py','training/melody_policy.py','training/note_loop_guard.py','training/note_repetition.py','training/weights/interval-note-v2.safetensors','training/weights/interval-note-v2.json','training/weights/CC0-SOURCE-LICENSE.txt','desktop/tests/NextNoteClient.cpp','desktop/MODEL-SWITCH.md','desktop/MELODY-POLICY.md']
if source.resolve() != target.resolve():
    for name in files:
        if not (source/name).is_file(): raise SystemExit('更新包不完整，未更新：'+name)
    backup = target/'desktop/.update-backups'/str(time.time_ns())
    for name in files:
        destination = target/name
        if destination.exists():
            saved = backup/name; saved.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(destination,saved)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/name,destination)
    print('原文件已备份：'+str(backup),flush=True)
# ZIP extraction and copy2 can preserve timestamps older than existing object
# files. Refresh all build inputs, even when updating from the target folder
# itself, so CMake cannot link a new Main.cpp against stale ProjectIO objects.
for name in files:
    destination = target/name
    if destination.suffix in ('.cpp', '.h') or destination.name == 'CMakeLists.txt':
        destination.touch()
print('已刷新编译源文件，重新编译AI接入；保留JUCE、工程和模型。',flush=True)
PY
bash "$target_root/desktop/build-mac.sh"
