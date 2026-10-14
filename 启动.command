#!/bin/zsh
cd -- "$(dirname -- "$0")" || exit 1
if ! command -v node >/dev/null 2>&1; then
  echo "请先安装 Node.js 24.5 或以上。"
  read -r "?按回车关闭…"
  exit 1
fi
export PORT="${PORT:-3001}"
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "端口 $PORT 已有程序运行。请在旧程序终端按 Control+C 停止，再重新打开本文件。"
  read -r "?按回车关闭…"
  exit 1
fi
node --use-env-proxy --env-file-if-exists=.env server.js &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null' EXIT INT TERM
for i in {1..50}; do
  if curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/api/config" >/dev/null 2>&1; then
    open "http://127.0.0.1:$PORT"
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "启动失败，请查看上面的错误。"
    read -r "?按回车关闭…"
    exit 1
  fi
  sleep 0.2
done
wait "$server_pid"
