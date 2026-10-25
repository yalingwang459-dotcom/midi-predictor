"""Package reviewed desktop source updates; bundle only the reviewed 1.8MB learned note weights; no secrets or SDKs."""
from pathlib import Path
import time
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent.parent
FILES=['更新已有桌面版.command','启动桌面AI.command','启动多乐器AI.command','诊断桌面AI.command','desktop/CMakeLists.txt','desktop/build-mac.sh',
       'desktop/README.md','desktop/AI-MODELS.md','desktop/TONE-HARMONY.md',
       'public/soundfonts/GeneralUser-GS.sf2','public/soundfonts/GENERALUSER-LICENSE.txt','public/soundfonts/GENERALUSER-SOURCE.json',
       'desktop/vendor/tinysoundfont/tsf.h','desktop/vendor/tinysoundfont/LICENSE','desktop/vendor/tinysoundfont/NOTICE',
       'desktop/examples/harmony-source.json','desktop/examples/harmony-guided.json','desktop/examples/harmony-unguided.json','desktop/examples/harmony-validation.json',
       *[str(path.relative_to(ROOT)) for path in sorted((ROOT/'desktop/examples/tone-harmony-comparison').glob('*'))],
       'public/soundfonts/ATTRIBUTION.md','public/soundfonts/SALAMANDER-README.txt','public/soundfonts/manifest.json',
       *['desktop/examples/'+n for n in ['README.md','multitrack-model-example.json','multitrack-model-example.mid','multitrack-model-example.wav','multitrack-validation.json']],
       *['desktop/src/'+n for n in ['Main.cpp','Text.h','AIClient.h','AISuggestion.h','ProjectIO.cpp','ProjectIO.h','Score.h','StudioEngine.cpp','StudioEngine.h']],
       *['desktop/tests/'+n for n in ['CoreTests.cpp','IOTests.cpp','ClientTests.cpp','client_fixture.py']],
       *['training/'+n for n in ['__init__.py','desktop_service.py','aria_backend.py','harmony.py','multitrack_backend.py','predict.py','model.py','tokenizer.py','train.py','aria-requirements.txt','multitrack-requirements.txt','multitrack-inference-requirements.txt','inference-requirements.txt',
          'vendor/__init__.py','vendor/skytnt/__init__.py','vendor/skytnt/midi_model.py','vendor/skytnt/midi_tokenizer.py','vendor/skytnt/LICENSE','vendor/skytnt/NOTICE']]]
FILES=[name for name in FILES if '/examples/' not in name]+['training/melody_arranger.py','desktop/AUTO-ARRANGE.md','training/next_note.py','启动音符补全AI.command','desktop/NEXT-NOTE.md','desktop/src/NextNoteSuggestion.h','training/interval_note_model.py','training/interval_note_backend.py','training/melody_policy.py','training/note_loop_guard.py','training/note_repetition.py','training/weights/interval-note-v2.safetensors','training/weights/interval-note-v2.json','training/weights/CC0-SOURCE-LICENSE.txt','desktop/tests/NextNoteClient.cpp','desktop/MODEL-SWITCH.md','desktop/MELODY-POLICY.md']
output=ROOT/'desktop/updates/next-note-policy-candidate-0.6.0.zip'
prefix='旋律条件测试0.6.0/'
with ZipFile(output,'w',ZIP_DEFLATED) as archive:
    for relative in FILES:
        source=ROOT/relative
        item=ZipInfo(prefix+relative)
        # ZipInfo otherwise defaults to 1980; that can hide changed sources
        # from an incremental native build after extraction.
        item.date_time=time.localtime(max(source.stat().st_mtime,315532800))[:6]
        item.create_system=3
        item.external_attr=(0o100755 if source.suffix in ('.sh','.command') else 0o100644)<<16
        item.compress_type=ZIP_DEFLATED
        archive.writestr(item,source.read_bytes())
with ZipFile(output) as archive:
    for relative in FILES:
        assert archive.read(prefix+relative)==(ROOT/relative).read_bytes()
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
