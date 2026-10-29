#!/bin/bash
set -euo pipefail
if [[ "$(uname -s)" != Darwin ]];then echo "此更新用于 macOS。";exit 1;fi
if pgrep -f "/Midi Studio.app/Contents/MacOS/" >/dev/null;then echo "请先保存工程并退出 Midi Studio，再打开本更新。";exit 1;fi
source_root="$(cd "$(dirname "$0")" && pwd)"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "更新未完成，请保留上面的错误信息。"; fi; read -r -p "按回车关闭此窗口…"; exit "$result"' EXIT
printf '%s\n' '请先关闭 Midi Studio。会先定位已构建的项目；有多个时再请你选择。' '更新单音动机模型与桌面协议；备份原文件，保留工程和JUCE，不启动训练。'
target_root="$(python3 - "$source_root" <<'TARGET_PY'
from pathlib import Path
import sys
current=Path(sys.argv[1])
def installed(path):
    return (path/'desktop/build-mac.sh').is_file() and (path/'desktop/.deps/JUCE/.git').is_dir()
preferred=Path.home()/'Downloads/midi-predictor-main'
if installed(current):
    print(current)
elif installed(preferred):
    print(preferred)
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
import hashlib,json
manifest_path=source/'单音修复文件清单.json'
manifest=json.loads(manifest_path.read_text())
for name,expected in manifest['files'].items():
 relative=Path(name)
 if relative.is_absolute() or '..' in relative.parts:raise SystemExit('更新文件清单路径无效，未更新')
 path=source/relative
 if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise SystemExit('更新包不完整或文件已改变，未更新：'+name)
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
 'desktop/AUTO-ARRANGE.md', 'training/next_note.py', '启动动机音符AI.command', 'desktop/NEXT-NOTE.md','desktop/src/NextNoteSuggestion.h','training/interval_note_model.py','training/interval_note_backend.py','training/melody_policy.py','training/note_loop_guard.py','training/note_repetition.py','training/weights/interval-note-v2.safetensors','training/weights/interval-note-v2.json','training/weights/CC0-SOURCE-LICENSE.txt','desktop/tests/NextNoteClient.cpp','desktop/MODEL-SWITCH.md','desktop/MELODY-POLICY.md']
files += ['training/motif_plan.py','training/motif_note_backend.py','training/capacity_note_model.py','training/fresh_note_model.py','training/temporal_note_model.py','training/motif-inference-requirements.txt','training/weights/motif-plan-v1.safetensors','training/weights/motif-plan-v1.json','training/weights/MOTIF-SOURCE-NOTES.md','停止动机AI.command']
files += ['public/soundfonts/piano.json', 'public/soundfonts/epiano.json', 'public/soundfonts/strings.json', 'public/soundfonts/bass.json', 'public/soundfonts/guitar.json', 'public/soundfonts/flute.json', 'public/soundfonts/synth.json', 'public/soundfonts/pad.json']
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
    if destination.suffix in ('.cpp', '.h', '.py') or destination.name == 'CMakeLists.txt':
        destination.touch()
print('已刷新编译源文件，重新编译AI接入；保留JUCE、工程和模型。',flush=True)
PY
STUDIO_OPEN_APP=0 bash "$target_root/desktop/build-mac.sh"
python3 - "$target_root" <<'ACTIVATE'
from pathlib import Path
import shutil,sys,time
root=Path(sys.argv[1]);old=root/'启动音符补全AI.command'
if old.exists():
 backup=root/'desktop/.update-backups'/('motif-launcher-'+str(time.time_ns()));backup.mkdir(parents=True);shutil.copy2(old,backup/old.name)
shutil.copy2(root/'启动动机音符AI.command',old);old.chmod(0o755)
for name in ('启动动机音符AI.command','停止动机AI.command'):(root/name).chmod(0o755)
ACTIVATE
bash "$target_root/启动动机音符AI.command"
open "$target_root/desktop/build/MidiStudio_artefacts/Release/Midi Studio.app"
echo '更新完成：查看“动机单音模型 · 31b0992e”。AI在后台运行，可以关闭其他旧终端。'

