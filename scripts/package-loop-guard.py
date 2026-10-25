#!/usr/bin/env python3
"""Build small offline repair archive, excluding every model, corpus and audio asset."""
import hashlib,json,sys,time
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
root=Path(__file__).resolve().parent.parent
runtime=['__init__.py','desktop_service.py','aria_backend.py','harmony.py','multitrack_backend.py','predict.py','model.py','tokenizer.py','train.py','melody_arranger.py','next_note.py','interval_note_model.py','interval_note_backend.py','melody_policy.py','note_loop_guard.py','note_repetition.py']
files={str(p.relative_to(root)):p.read_bytes() for p in sorted((root/'desktop/src').glob('*')) if p.is_file()}
files.update({'training/'+n:(root/'training'/n).read_bytes() for n in runtime})
files.update({str(p.relative_to(root)):p.read_bytes() for p in (root/'training/vendor').rglob('*') if p.is_file() and p.suffix=='.py'})
# Preserve the vendor notices when copying the bundled runtime.
for n in ('training/vendor/skytnt/LICENSE','training/vendor/skytnt/NOTICE'):files[n]=(root/n).read_bytes()
prefix='同音循环修复/'
items={prefix+'files/'+n:data for n,data in files.items()}
items[prefix+'files.json']=(json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()},indent=2)+'\n').encode()
items[prefix+'install.py']=(root/'scripts/install-loop-guard.py').read_bytes()
items[prefix+'修复连续同音.command']='#!/bin/bash\ncd "$(dirname "$0")"\npython3 install.py\nresult=$?\nread -r -p "按回车关闭窗口…"\nexit "$result"\n'.encode()
items[prefix+'说明.txt']='先保存工程并退出 Midi Studio，再双击“修复连续同音.command”。自动备份并增量构建原项目，复用已有模型、音源、JUCE和Python环境；不训练、不下载依赖。完成后保留新服务终端开启。默认最多4个连续同音，可在应用取消“同音保护（最多4次）”。这是选音规则，并非新训练模型。无法解决交替循环或保证好听。Mac完整构建须在你的电脑执行，云端仅通过Linux GUI语法、核心、音频与服务测试。\n'.encode()
output=Path(sys.argv[1]) if len(sys.argv)>1 else root/'desktop/updates/note-loop-guard-repair.zip'
output.parent.mkdir(parents=True,exist_ok=True)
with ZipFile(output,'w',ZIP_DEFLATED) as z:
 for name,data in items.items():
  info=ZipInfo(name,time.localtime()[:6]);info.create_system=3;info.external_attr=(0o100755 if name.endswith('.command') else 0o100644)<<16;info.compress_type=ZIP_DEFLATED;z.writestr(info,data)
with ZipFile(output) as z:
 assert all(z.read(n)==data for n,data in items.items())
print(output,output.stat().st_size,'bytes',len(files),'source files; no weights/audio/corpora')
