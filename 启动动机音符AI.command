#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then echo '此启动文件用于 Apple Silicon Mac。'; exit 1; fi
if [[ ! -f 'desktop/build/MidiStudio_artefacts/Release/Midi Studio.app/Contents/Info.plist' ]]; then echo '请先运行“更新单音预测修复.command”，完成桌面协议适配。'; exit 1; fi
python3 - <<'PY'
import plistlib
from pathlib import Path
p=Path('desktop/build/MidiStudio_artefacts/Release/Midi Studio.app/Contents/Info.plist')
v=plistlib.loads(p.read_bytes()).get('CFBundleShortVersionString','0')
if tuple(int(x) for x in v.split('.')[:3])<(0,7,0):raise SystemExit('旧桌面版不能验证新模型，请先运行“更新单音预测修复.command”。')
PY
if [[ ! -x .venv-aria/bin/python ]]; then
  runtime_python=''
  for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys;sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)' 2>/dev/null; then runtime_python="$candidate"; break; fi
  done
  if [[ -z "$runtime_python" ]]; then echo '需要 Python 3.11–3.13。';exit 1;fi
  "$runtime_python" -m venv .venv-aria
fi
if ! .venv-aria/bin/python -c 'import torch,safetensors;assert torch.__version__.startswith("2.9.")' 2>/dev/null; then .venv-aria/bin/python -m pip install -r training/motif-inference-requirements.txt;fi
.venv-aria/bin/python - <<'PY'
import torch
torch.set_num_threads(1)
from training.motif_note_backend import MotifNoteEngine
MotifNoteEngine()
print('已校验动机模型；无需下载音乐模型，不会训练。')
PY
nohup .venv-aria/bin/python -u -m training.desktop_service --backend motif --replace-existing > desktop/motif-ai.log 2>&1 &
model_pid=$!
printf '%s\n' "$model_pid" > desktop/motif-ai.pid
.venv-aria/bin/python - <<'PY'
import json,time,urllib.request
for _ in range(40):
 try:
  with urllib.request.urlopen('http://127.0.0.1:54329/health',timeout=1) as r:info=json.load(r)
  if info.get('model')=='motif-plan-semi-markov-v1' and info.get('sha256')=='31b0992ee5193e8997af5cadc7e73ccb5508026be4837fb3b1e5c3b3487607a8' and info.get('decoding_policy')=='posterior-episode-plan-v2':break
 except Exception:pass
 time.sleep(.5)
else:raise SystemExit('新服务尚未就绪，请查看 desktop/motif-ai.log；没有把旧模型当作修复成功。')
print('动机单音预测已在本机后台启动。可以关闭此终端；停止请双击“停止动机AI.command”。')
PY
