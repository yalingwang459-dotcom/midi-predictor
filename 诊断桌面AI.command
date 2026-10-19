#!/bin/bash
# Reuse installed packages/weights and expose the inference traceback locally.
set -euo pipefail
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "诊断服务未启动，请保留以上错误。"; fi; read -r -p "按回车关闭窗口…"; exit "$result"' EXIT
python3 - "$(dirname "$0")" <<'PY'
import ast
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

downloads = Path.home()/'Downloads'
preferred = downloads/'midi-predictor-453800848dbe6fbf94adbb5c1330a0d42f7eefee'
candidates = [preferred, Path(sys.argv[1]), *sorted(downloads.glob('midi-predictor*'))]
root = next((p for p in candidates if (p/'training/desktop_service.py').is_file()
             and (p/'.venv-aria/bin/python').is_file()), None)
if root is None:
    raise SystemExit('没有找到已安装桌面AI的原项目；没有修改文件或停止进程。')
cache = root/'training/runs/aria-cache'
weights = list(cache.glob('models--loubb--aria-medium-base/snapshots/*/model-gen.safetensors'))
if not weights:
    raise SystemExit('原项目缓存没有找到Aria权重，未停止原服务或重新下载；请保留本提示。')
# The cache-fix package carries the reviewed adapter next to this launcher.
adapter_patch = Path(sys.argv[1])/'aria_backend.py'
if adapter_patch.is_file():
    replacement = adapter_patch.read_text()
    tree = ast.parse(replacement)
    names = {node.name for node in tree.body if isinstance(node,ast.ClassDef)}
    if not {'AriaEngine','AriaMLXSamplingModel'} <= names or '5e6b07ee2680f0044deea30da613d89b12e3e30d012d1812b388d6b8d8306c90' not in replacement:
        raise SystemExit('修复文件格式或官方权重标识不符，未更新或停止服务。')
    adapter = root/'training/aria_backend.py'
    if not adapter.is_file(): raise SystemExit('原项目缺少Aria适配器，未停止服务。')
    backup = adapter.with_name('aria_backend.py.before-mlx-cache-fix')
    if not backup.exists(): backup.write_bytes(adapter.read_bytes())
    adapter.write_text(replacement)
    print('已更新MLX缓存位置兼容修复；原适配器已备份，权重未改动。',flush=True)
service = root/'training/desktop_service.py'
text = service.read_text()
old = "            except Exception:\n                self.reply(500, {'error': '音乐模型推理失败；原工程未改动'})"
new = "            except Exception:\n                import traceback\n                traceback.print_exc()\n                self.reply(500, {'error': '音乐模型推理失败；原工程未改动。请查看诊断终端末尾错误。'})"
if old in text:
    updated = text.replace(old, new, 1)
    ast.parse(updated)
    backup = service.with_name('desktop_service.py.before-diagnostics')
    if not backup.exists(): backup.write_text(text)
    service.write_text(updated)
elif 'traceback.print_exc()' not in text:
    raise SystemExit('服务文件版本不同，未修改或停止进程；请保留本提示。')

# Identify the exact listening process and module before stopping anything.
result = subprocess.run(['lsof','-nP','-t','-iTCP:54329','-sTCP:LISTEN'],
                        capture_output=True, text=True)
listeners = sorted(set(result.stdout.split()))
for pid in listeners:
    command = subprocess.run(['ps','-p',pid,'-o','command='],capture_output=True,text=True).stdout
    if 'training.desktop_service' not in command.split():
        raise SystemExit('54329端口被其他程序占用，未停止该程序：PID '+pid)
for pid in listeners:
    try: os.kill(int(pid),signal.SIGTERM)
    except ProcessLookupError: pass
for attempt in range(50):
    check = subprocess.run(['lsof','-nP','-t','-iTCP:54329','-sTCP:LISTEN'],capture_output=True,text=True)
    if not check.stdout.strip(): break
    time.sleep(.1)
else:
    raise SystemExit('原服务尚未退出，未强制结束或启动第二个服务。')
os.chdir(root)
print('项目：'+str(root),flush=True)
print('启动诊断服务：复用现有环境和模型，不安装依赖，不训练。',flush=True)
print('显示就绪后回到Midi Studio：检查音乐模型，再点击一次AI续写。',flush=True)
print('若失败，请截图本窗口最下面的Traceback错误。',flush=True)
os.environ['HF_HUB_OFFLINE']='1'
python = str(root/'.venv-aria/bin/python')
# The engine verifies the official checksum again before loading these bytes.
os.execv(python,[python,'-u','-m','training.desktop_service','--backend','aria','--checkpoint',str(weights[0])])
PY
