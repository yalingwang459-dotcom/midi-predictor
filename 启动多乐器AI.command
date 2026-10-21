#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "音乐模型尚未连接；没有修改工程，也没有自动训练。请保留上面的错误信息。"; fi; read -r -p "按回车关闭窗口…"; exit "$result"' EXIT
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then echo '本版预训练钢琴模型需要 Apple Silicon Mac。'; exit 1; fi
service_root="$(python3 - "$PWD" <<'PY'
from pathlib import Path
import sys
current=Path(sys.argv[1])
downloads=Path.home()/'Downloads'
preferred=downloads/'midi-predictor-453800848dbe6fbf94adbb5c1330a0d42f7eefee'
def installed(path):
    return (path/'desktop/.deps/JUCE/.git').exists() and (path/'training/multitrack_backend.py').is_file() and (path/'training/melody_arranger.py').is_file()
if installed(current): selected=current
elif installed(preferred): selected=preferred
else:
    matches=[path for path in downloads.glob('midi-predictor*') if installed(path)]
    if len(matches)!=1: raise SystemExit('请先完成0.3.2桌面更新，再从原项目文件夹启动多乐器AI；未另建模型缓存。')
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
.venv-aria/bin/python -m pip install -r training/multitrack-requirements.txt
# Keep upstream versions fixed; --no-deps avoids replacing pinned ariautils with upstream HEAD.
.venv-aria/bin/python -m pip install --no-deps \
  'ariautils @ git+https://github.com/EleutherAI/aria-utils.git@7c815755c6889a784b6a1b3343e9e8daa3e7d128' \
  'aria @ git+https://github.com/EleutherAI/aria.git@c2f67bc90b49335543c0249fe00fb84a9337faf8'
echo '启动0.3.2旋律自动配器、钢琴续写与自选编配。首次额外下载约468MB多轨模型；原有Aria权重复用，不训练，不调用OpenAI。'
echo '模型加载完成后会接替现有本地AI服务。多乐器为旋律事件约束生成，听感和Mac延迟仍需验收。'
HF_HUB_DISABLE_XET=1 .venv-aria/bin/python -u -m training.desktop_service --backend studio --replace-existing
