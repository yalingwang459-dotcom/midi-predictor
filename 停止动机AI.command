#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f desktop/motif-ai.pid ]];then echo '没有本修复服务的进程记录。';exit 0;fi
model_pid="$(cat desktop/motif-ai.pid)"
if [[ ! "$model_pid" =~ ^[0-9]+$ ]];then echo '进程记录无效，未终止其他进程。';exit 1;fi
model_command="$(ps -ww -p "$model_pid" -o command= 2>/dev/null || true)"
if [[ "$model_command" == *'training.desktop_service --backend motif'* ]];then kill "$model_pid";echo '动机单音预测服务已停止。';elif [[ -n "$model_command" ]];then echo '该进程不属于本模型，未终止。';exit 1;fi
rm -f desktop/motif-ai.pid
