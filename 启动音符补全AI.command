#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "音乐模型尚未连接；没有修改工程，也没有自动训练。请保留上面的错误信息。"; fi; read -r -p "按回车关闭窗口…"; exit "$result"' EXIT
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then echo '本版单音符模型需要 Apple Silicon Mac。'; exit 1; fi
service_root="$(python3 - "$PWD" <<'PY'
from pathlib import Path
import sys
current=Path(sys.argv[1])
downloads=Path.home()/'Downloads'
preferred=downloads/'midi-predictor-453800848dbe6fbf94adbb5c1330a0d42f7eefee'
def installed(path):
    return (path/'desktop/.deps/JUCE/.git').exists() and (path/'training/multitrack_backend.py').is_file() and (path/'training/interval_note_backend.py').is_file()
if installed(current): selected=current
elif installed(preferred): selected=preferred
else:
    matches=[path for path in downloads.glob('midi-predictor*') if installed(path)]
    if len(matches)!=1: raise SystemExit('请先完成0.5.0桌面更新，再从原项目文件夹启动音符补全AI；未另建模型缓存。')
    selected=matches[0]
print(selected)
PY
)"
cd "$service_root"
echo "使用原项目：$service_root"
ai_python=""
for candidate in python3.13 python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)' 2>/dev/null; then ai_python="$candidate"; break; fi
done
if [[ -z "$ai_python" ]]; then echo '需要 Python 3.11–3.13；请安装后重新打开本文件。'; exit 1; fi
if [[ ! -x .venv-aria/bin/python ]]; then "$ai_python" -m venv .venv-aria; fi
.venv-aria/bin/python -m pip install -r training/multitrack-inference-requirements.txt
echo '单音符补全0.5.0：默认加载随包附带约1.8MB新模型；原模型选中后才加载缓存，不加载Aria，不训练。'
echo '保持此窗口打开；最低配Mac性能尚未认证。'
HF_HUB_DISABLE_XET=1 .venv-aria/bin/python -u -m training.desktop_service --backend note --replace-existing
