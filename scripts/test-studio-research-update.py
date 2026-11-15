import hashlib,importlib.util,json,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import io
spec=importlib.util.spec_from_file_location('update',Path(__file__).with_name('studio_research_update.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class UpdateTests(unittest.TestCase):
 def test_reuses_existing_torch_and_installs_only_audio_dependencies(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);python=root/'.venv-aria/bin/python';python.parent.mkdir(parents=True);python.touch()
   with patch.object(m.subprocess,'run',side_effect=[SimpleNamespace(returncode=0),SimpleNamespace(returncode=1),SimpleNamespace(returncode=0)]) as runner:
    self.assertEqual(m.python_for(root),python)
    install=runner.call_args_list[-1].args[0]
    self.assertIn('onnxruntime==1.23.2',install);self.assertNotIn('torch==2.9.1',install)
 def test_ready_environment_does_not_download_again(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);python=root/'.venv-aria/bin/python';python.parent.mkdir(parents=True);python.touch()
   with patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as runner:
    self.assertEqual(m.python_for(root),python);self.assertEqual(runner.call_count,2)
 def test_unique_download_project_detected_without_dialog(self):
  with tempfile.TemporaryDirectory() as d:
   home=Path(d);target=home/'Downloads/midi-predictor-main';(target/'desktop/.deps/JUCE/.git').mkdir(parents=True);(target/'desktop/build-mac.sh').touch()
   with patch.object(Path,'home',return_value=home),patch.object(m.subprocess,'check_output') as dialog:
    self.assertEqual(m.choose_root(home/'package'),target.resolve());dialog.assert_not_called()
 def test_multiple_projects_require_explicit_folder_selection(self):
  with tempfile.TemporaryDirectory() as d:
   home=Path(d)
   for name in ('one','two'):
    target=home/'Downloads'/name;(target/'desktop/.deps/JUCE/.git').mkdir(parents=True);(target/'desktop/build-mac.sh').touch()
   with patch.object(Path,'home',return_value=home),patch.object(m.subprocess,'check_output',return_value=str(target)) as dialog:
    self.assertEqual(m.choose_root(home/'package'),target.resolve());dialog.assert_called_once()
 def fixture(self,root):
  source=root/'package';target=root/'original';source.mkdir();target.mkdir();files={}
  for name in ('desktop/src/Main.cpp','training/new.py'):
   p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('new');files[name]=m.digest(p)
  (source/'update-payload.json').write_text(json.dumps(dict(files=files)));(target/'desktop/src').mkdir(parents=True);(target/'desktop/src/Main.cpp').write_text('old');(target/'song.json').write_text('user music');return source,target
 def test_backup_restore_preserves_user_data(self):
  with tempfile.TemporaryDirectory() as d:
   source,target=self.fixture(Path(d));app=target/m.APP;app.mkdir(parents=True);(app/'old').write_text('original binary');backup=m.install(source,target)
   self.assertEqual((target/'desktop/src/Main.cpp').read_text(),'new');m.restore(backup)
   self.assertEqual((target/'desktop/src/Main.cpp').read_text(),'old');self.assertFalse((target/'training/new.py').exists());self.assertEqual((target/'song.json').read_text(),'user music');self.assertEqual((app/'old').read_text(),'original binary')
 def test_corrupt_payload_never_copies(self):
  with tempfile.TemporaryDirectory() as d:
   source,target=self.fixture(Path(d));(source/'training/new.py').write_text('damaged')
   with self.assertRaises(ValueError):m.install(source,target)
   self.assertEqual((target/'desktop/src/Main.cpp').read_text(),'old');self.assertFalse((target/'desktop/.update-backups').exists())
 def test_build_failure_automatically_restores(self):
  with tempfile.TemporaryDirectory() as d:
   source,target=self.fixture(Path(d))
   def fail(*args,**kwargs):raise subprocess.CalledProcessError(1,'build')
   with self.assertRaises(subprocess.CalledProcessError):m.build_update(source,target,fail)
   self.assertEqual((target/'desktop/src/Main.cpp').read_text(),'old');self.assertEqual((target/'song.json').read_text(),'user music');self.assertFalse((target/'training/new.py').exists())
 def test_path_escape_refused(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):m.safe_path(Path(d),'../user-song.json')
 def test_partial_new_app_removed_on_failed_build(self):
  with tempfile.TemporaryDirectory() as d:
   source,target=self.fixture(Path(d))
   def fail(*args,**kwargs):
    (target/m.APP).mkdir(parents=True);raise subprocess.CalledProcessError(1,'build')
   with self.assertRaises(subprocess.CalledProcessError):m.build_update(source,target,fail)
   self.assertFalse((target/m.APP).exists());self.assertEqual((target/'song.json').read_text(),'user music')
 def test_framework_python_process_owned_by_matching_health(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'desktop').mkdir();(root/'desktop/research-ai.pid').write_text('123')
   health=io.BytesIO(json.dumps(dict(instance_pid=123,project_root=str(root.resolve()))).encode())
   with patch.object(m.subprocess,'run',return_value=SimpleNamespace(stdout='/Library/Python -u -m training.desktop_service --backend research')),patch.object(m.urllib.request,'urlopen',return_value=health),patch.object(m.os,'kill') as kill:
    m.stop_service(root);kill.assert_called_once_with(123,m.signal.SIGTERM)
 def test_other_project_service_not_stopped(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'desktop').mkdir();(root/'desktop/research-ai.pid').write_text('123');health=io.BytesIO(json.dumps(dict(instance_pid=123,project_root='/other')).encode())
   with patch.object(m.subprocess,'run',return_value=SimpleNamespace(stdout='/Library/Python -u -m training.desktop_service --backend research')),patch.object(m.urllib.request,'urlopen',return_value=health),patch.object(m.os,'kill') as kill:
    m.stop_service(root);kill.assert_not_called()
if __name__=='__main__':unittest.main()
