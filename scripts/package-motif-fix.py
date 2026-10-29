#!/usr/bin/env python3
"""One complete source-update candidate; no datasets, SDKs, credentials or training checkpoints."""
import ast,hashlib,json,time
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent.parent

def files():
 text=(ROOT/'更新单音预测修复.command').read_text();part=text[text.index('files = ['):text.index('if source.resolve() != target.resolve():')];tree=ast.parse(part);result=[]
 for node in tree.body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='files' for t in node.targets):result=list(ast.literal_eval(node.value))
  if isinstance(node,ast.AugAssign) and isinstance(node.target,ast.Name) and node.target.id=='files':result+=ast.literal_eval(node.value)
 return list(dict.fromkeys(result))
def main():
 (ROOT/'试听修复前后.html').write_bytes((ROOT/'training/review/motif-v57-preview.html').read_bytes())
 names=files()+['更新单音预测修复.command','单音修复说明.md','试听修复前后.html']
 names+=['public/soundfonts/'+n+'.json' for n in ('piano','epiano','strings','bass','guitar','flute','synth','pad')]
 names=list(dict.fromkeys(names));assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '/runs/' not in n and '/data/' not in n and not n.endswith(('.pt','.pth')) for n in names)
 hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names};manifest=dict(version='0.7.0-candidate',files=hashes,scope='Personal research source update; Macbuild/latency not locally certified; no raw training data/SDKs/secret files.');(ROOT/'单音修复文件清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');names+=['单音修复文件清单.json'];target=ROOT/'desktop/updates/single-note-cycle-fix-0.7.0-candidate.zip';prefix='单音循环修复候选0.7.0/'
 with ZipFile(target,'w',ZIP_DEFLATED) as z:
  for name in names:
   source=ROOT/name;info=ZipInfo(prefix+name,time.localtime(max(source.stat().st_mtime,315532800))[:6]);info.create_system=3;info.external_attr=(0o100755 if source.suffix in ('.command','.sh') else 0o100644)<<16;info.compress_type=ZIP_DEFLATED;z.writestr(info,source.read_bytes())
 with ZipFile(target) as z:
  for name in names:assert z.read(prefix+name)==(ROOT/name).read_bytes()
 report=dict(file=str(target.relative_to(ROOT)),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),bytes=target.stat().st_size,files=len(names),all_payload_bytes_verified=True,no_user_installation_performed=True,mac_installer_execution_verified=False)
 (ROOT/'training/reports/motif-fix-package-v57.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
