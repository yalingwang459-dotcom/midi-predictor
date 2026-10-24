import hashlib,importlib.util,json,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('loop_installer',Path(__file__).resolve().parents[2]/'scripts/install-loop-guard.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class InstallerTests(unittest.TestCase):
 def bundle(self,root):
  b=root/'bundle';(b/'files/training').mkdir(parents=True);(b/'files/training/code.py').write_bytes(b'new')
  (b/'files.json').write_text(json.dumps({'training/code.py':hashlib.sha256(b'new').hexdigest()}));return b
 def test_integrity_failure_before_copy(self):
  with tempfile.TemporaryDirectory() as d:
   b=self.bundle(Path(d));(b/'files/training/code.py').write_bytes(b'corrupt')
   with self.assertRaises(ValueError):m.verify_bundle(b)
 def test_backup_preserves_original(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);b=self.bundle(root);target=root/'project';(target/'training').mkdir(parents=True);(target/'training/code.py').write_bytes(b'old')
   backup=m.copy_with_backup(b,target,m.verify_bundle(b));self.assertEqual((backup/'training/code.py').read_bytes(),b'old');self.assertEqual((target/'training/code.py').read_bytes(),b'new')
 def test_path_escape_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   b=self.bundle(Path(d));(b/'files.json').write_text(json.dumps({'../escape':'bad'}))
   with self.assertRaises(ValueError):m.verify_bundle(b)
