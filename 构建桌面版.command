#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "桌面版尚未构建成功，请保留上方错误信息。"; fi; read -r -p "按回车关闭此窗口…"; exit "$result"' EXIT
bash desktop/build-mac.sh
