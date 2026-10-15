#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
finish() {
  code=$?
  if [ "$code" -ne 0 ]; then
    echo ""
    echo "训练未完成。请保留此窗口的错误信息；不会用随机权重替代。"
  fi
  echo ""
  read -r -p "按回车关闭窗口……" unused || true
}
trap finish EXIT

training_python=""
for candidate in python3.13 python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
    training_python="$candidate"
    break
  fi
done
if [ -z "$training_python" ]; then
  echo "需要Python 3.11–3.13。已打开Python 3.12.10官方页面，请选择macOS 64-bit universal2 installer，安装后再次双击本文件。"
  open "https://www.python.org/downloads/release/python-31210/"
  exit 1
fi
if [ ! -x .venv-music/bin/python ]; then
  "$training_python" -m venv .venv-music
fi
echo "检查并安装训练依赖；这与Ollama模型是两套独立环境。"
.venv-music/bin/python -m pip install -r training/requirements.txt
echo "正在准备CC0四重奏语料并训练。此过程不使用OpenAI API，不需要密钥。"
.venv-music/bin/python -u -m training.workflow
