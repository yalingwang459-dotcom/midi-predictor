#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'result=$?; read -r -p "按回车关闭此窗口…"; exit "$result"' EXIT
python3 scripts/studio_research_update.py --launch-only
