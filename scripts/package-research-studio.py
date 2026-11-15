"""Small source/weight inspection bundle; preserves installed SDK, soundfont and projects."""
import hashlib,json,shutil,time
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=set(['training/inference-requirements.txt','training/multitrack-inference-requirements.txt','training/requirements-audio.txt','scripts/test-studio-audio-native.py','更新并打开研究Studio.command','启动研究检查AI.command','回退研究检查版.command','停止研究检查AI.command','研究检查说明.md','scripts/studio_research_update.py','desktop/CMakeLists.txt','desktop/build-mac.sh','desktop/README.md','desktop/RESEARCH-CHECK.md'])
for folder in ('desktop/src','desktop/tests','training'):
 files.update(str(p.relative_to(ROOT)) for p in (ROOT/folder).iterdir() if p.is_file() and p.suffix in ('.py','.cpp','.h'))
for folder in ('training/vendor','desktop/vendor/tinysoundfont'):
 files.update(str(p.relative_to(ROOT)) for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and (p.suffix in ('.py','.h') or p.name in ('LICENSE','NOTICE')))
files.update(str(p.relative_to(ROOT)) for p in (ROOT/'training/weights/studio-research').iterdir() if p.is_file())
files.update('training/weights/'+name for name in ('interval-note-v2.safetensors','interval-note-v2.json','CC0-SOURCE-LICENSE.txt'))
files.update(str(p.relative_to(ROOT)) for p in (ROOT/'training/weights/audio-melody').iterdir() if p.is_file())
spec=json.loads((ROOT/'training/weights/studio-research/manifest.json').read_text());header=(ROOT/'desktop/src/ResearchModels.h').read_text()
for profile in spec['profiles'].values():
 assert sha(ROOT/'training/weights/studio-research'/profile['file'])==profile['sha256'];assert profile['sha256'] in header
payload=dict(version='0.9.2-inspection',files={name:sha(ROOT/name) for name in sorted(files)},not_included=['JUCE SDK','soundfont samples','training corpus','optimizer checkpoints','secrets'],model_quality_verified=False)
path=ROOT/'desktop/updates/studio-research-check-0.9.2.zip';path.parent.mkdir(exist_ok=True);prefix='Studio研究检查0.9.2/'
with ZipFile(path,'w',ZIP_DEFLATED) as archive:
 for name in sorted(files):
  source=ROOT/name;item=ZipInfo(prefix+name,time.localtime(source.stat().st_mtime)[:6]);item.create_system=3;item.external_attr=(0o100755 if source.suffix in ('.command','.sh') else 0o100644)<<16;item.compress_type=ZIP_DEFLATED;archive.writestr(item,source.read_bytes())
 archive.writestr(prefix+'update-payload.json',json.dumps(payload,indent=2).encode())
with ZipFile(path) as archive:
 for name in files:assert hashlib.sha256(archive.read(prefix+name)).hexdigest()==payload['files'][name]
report=dict(file=path.name,bytes=path.stat().st_size,sha256=sha(path),files=len(files),profiles=list(spec['profiles']),archive_bytes_verified=True,mac_app_binary_built_here=False,source_update_reuses_installed_JUCE_and_soundfont=True)
(ROOT/'desktop/updates/studio-research-check-0.9.2.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
