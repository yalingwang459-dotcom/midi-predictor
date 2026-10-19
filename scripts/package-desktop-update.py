"""Package reviewed desktop source updates; never bundle models, secrets or SDKs."""
from pathlib import Path
import time
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent.parent
FILES=['更新已有桌面版.command','启动桌面AI.command','诊断桌面AI.command','desktop/CMakeLists.txt','desktop/build-mac.sh',
       'desktop/README.md','desktop/AI-MODELS.md',
       *['desktop/src/'+n for n in ['Main.cpp','Text.h','AIClient.h','AISuggestion.h','ProjectIO.cpp','ProjectIO.h','Score.h','StudioEngine.cpp','StudioEngine.h']],
       *['desktop/tests/'+n for n in ['CoreTests.cpp','IOTests.cpp','ClientTests.cpp','client_fixture.py']],
       *['training/'+n for n in ['__init__.py','desktop_service.py','aria_backend.py','predict.py','model.py','tokenizer.py','train.py','aria-requirements.txt','inference-requirements.txt']]]
output=ROOT/'desktop/updates/ai-continuation-0.2.zip'
with ZipFile(output,'w',ZIP_DEFLATED) as archive:
    for relative in FILES:
        source=ROOT/relative
        item=ZipInfo('桌面续写接入0.2/'+relative)
        # ZipInfo otherwise defaults to 1980; that can hide changed sources
        # from an incremental native build after extraction.
        item.date_time=time.localtime(max(source.stat().st_mtime,315532800))[:6]
        item.create_system=3
        item.external_attr=(0o100755 if source.suffix in ('.sh','.command') else 0o100644)<<16
        item.compress_type=ZIP_DEFLATED
        archive.writestr(item,source.read_bytes())
with ZipFile(output) as archive:
    for relative in FILES:
        assert archive.read('桌面续写接入0.2/'+relative)==(ROOT/relative).read_bytes()
print(f'{output.name}: {output.stat().st_size} bytes; {len(FILES)} reviewed files verified')
diagnostic=ROOT/'desktop/updates/ai-diagnostics-0.2.zip'
with ZipFile(diagnostic,'w',ZIP_DEFLATED) as archive:
    source=ROOT/'诊断桌面AI.command'
    item=ZipInfo(source.name,date_time=time.localtime(source.stat().st_mtime)[:6])
    item.create_system=3
    item.external_attr=0o100755<<16
    item.compress_type=ZIP_DEFLATED
    archive.writestr(item,source.read_bytes())
with ZipFile(diagnostic) as archive:
    assert archive.read('诊断桌面AI.command')==(ROOT/'诊断桌面AI.command').read_bytes()
print(f'{diagnostic.name}: verified standalone diagnostic launcher')
cache_fix=ROOT/'desktop/updates/aria-mlx-cache-fix-0.2.zip'
with ZipFile(cache_fix,'w',ZIP_DEFLATED) as archive:
    for relative in ['诊断桌面AI.command','training/aria_backend.py']:
        source=ROOT/relative
        item=ZipInfo('MLX续写修复/'+source.name,date_time=time.localtime(source.stat().st_mtime)[:6])
        item.create_system=3
        item.external_attr=(0o100755 if source.suffix=='.command' else 0o100644)<<16
        item.compress_type=ZIP_DEFLATED
        archive.writestr(item,source.read_bytes())
with ZipFile(cache_fix) as archive:
    assert archive.read('MLX续写修复/aria_backend.py')==(ROOT/'training/aria_backend.py').read_bytes()
    assert archive.read('MLX续写修复/诊断桌面AI.command')==(ROOT/'诊断桌面AI.command').read_bytes()
print(f'{cache_fix.name}: verified cache-bound fix and restart launcher')
