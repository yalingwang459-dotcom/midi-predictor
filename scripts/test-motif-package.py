#!/usr/bin/env python3
"""Exercise the exact update copy block, including failure-before-write and backup."""
import contextlib,io,json,sys,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parent.parent
class PackageTests(unittest.TestCase):
 def fixture(self,d):
  with ZipFile(ROOT/'desktop/updates/single-note-cycle-fix-0.7.0-candidate.zip') as z:z.extractall(d)
  return Path(d)/'单音循环修复候选0.7.0'
 def execute(self,source,target):
  script=(source/'更新单音预测修复.command').read_text();start=script.index('python3 - "$source_root" "$target_root" <<\'PY\'\n')+len('python3 - "$source_root" "$target_root" <<\'PY\'\n');block=script[start:script.index('\nPY\n',start)];previous=sys.argv;sys.argv=['installer',str(source),str(target)]
  try:
   with contextlib.redirect_stdout(io.StringIO()):exec(compile(block,'update-payload','exec'),{})
  finally:sys.argv=previous
 def test_backup_preserves_project_sdk_venv_and_research_files(self):
  with tempfile.TemporaryDirectory() as d:
   source=self.fixture(d);target=Path(d)/'existing';(target/'desktop/src').mkdir(parents=True);(target/'desktop/src/Main.cpp').write_text('old source');sentinels=['score.json','desktop/.deps/JUCE/.git/keep','training/runs/checkpoint.pt','.venv-aria/keep']
   for name in sentinels:p=target/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('keep')
   self.execute(source,target);self.assertEqual((target/'desktop/src/Main.cpp').read_bytes(),(source/'desktop/src/Main.cpp').read_bytes());self.assertTrue(any(p.read_text()=='old source' for p in (target/'desktop/.update-backups').glob('*/desktop/src/Main.cpp')))
   for name in sentinels:self.assertEqual((target/name).read_text(),'keep')
 def test_incomplete_or_changed_payload_fails_before_target_writes(self):
  with tempfile.TemporaryDirectory() as d:
   source=self.fixture(d);target=Path(d)/'existing';target.mkdir();(target/'keep').write_text('keep');(source/'training/motif_plan.py').write_text('tampered')
   with self.assertRaises(SystemExit):self.execute(source,target)
   self.assertEqual(sorted(p.name for p in target.iterdir()),['keep'])
if __name__=='__main__':unittest.main()
