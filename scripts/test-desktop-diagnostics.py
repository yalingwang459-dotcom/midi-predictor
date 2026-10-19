"""Exercise the diagnostic launcher without launching MLX or killing processes."""
import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent.parent
PAYLOAD=(ROOT/'诊断桌面AI.command').read_text().split("<<'PY'\n",1)[1].rsplit('\nPY',1)[0]

class ExecReached(Exception): pass

class DiagnosticTests(unittest.TestCase):
    def fixture(self,home,weight=True):
        root=home/'Downloads/midi-predictor-test'
        service=root/'training/desktop_service.py';service.parent.mkdir(parents=True)
        service.write_text("""class Handler:
        def handle(self):
            try:
                generate()
            except Exception:
                self.reply(500, {'error': '音乐模型推理失败；原工程未改动'})
""")
        python=root/'.venv-aria/bin/python';python.parent.mkdir(parents=True);python.touch()
        if weight:
            weights=root/'training/runs/aria-cache/models--loubb--aria-medium-base/snapshots/test/model-gen.safetensors'
            weights.parent.mkdir(parents=True);weights.touch()
        return root,service

    def test_diagnostic_restart_preserves_source_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);root,service=self.fixture(home);before=service.read_text()
            answers=[SimpleNamespace(stdout='123\n'),SimpleNamespace(stdout='python -m training.desktop_service --backend aria'),SimpleNamespace(stdout='')]
            with patch('pathlib.Path.home',return_value=home),patch('sys.argv',['diagnostic',str(root)]),patch('subprocess.run',side_effect=answers),patch('os.kill') as kill,patch('os.chdir'),patch('os.execv',side_effect=ExecReached) as execute,patch.dict('os.environ',{},clear=False),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ExecReached):exec(compile(PAYLOAD,'launcher','exec'),{})
                kill.assert_called_once()
                args=execute.call_args.args[1]
                self.assertIn('--checkpoint',args)
            ast.parse(service.read_text())
            self.assertIn('traceback.print_exc()',service.read_text())
            self.assertEqual(service.with_name('desktop_service.py.before-diagnostics').read_text(),before)

    def test_unknown_port_owner_is_not_killed(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);root,_=self.fixture(home)
            answers=[SimpleNamespace(stdout='123\n'),SimpleNamespace(stdout='python unrelated.py')]
            with patch('pathlib.Path.home',return_value=home),patch('sys.argv',['diagnostic',str(root)]),patch('subprocess.run',side_effect=answers),patch('os.kill') as kill:
                with self.assertRaisesRegex(SystemExit,'其他程序'):exec(compile(PAYLOAD,'launcher','exec'),{})
                kill.assert_not_called()

    def test_missing_cache_does_not_touch_service_or_stop_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);root,service=self.fixture(home,False);before=service.read_text()
            with patch('pathlib.Path.home',return_value=home),patch('sys.argv',['diagnostic',str(root)]),patch('subprocess.run') as commands,patch('os.kill') as kill:
                with self.assertRaisesRegex(SystemExit,'没有找到Aria权重'):exec(compile(PAYLOAD,'launcher','exec'),{})
                commands.assert_not_called();kill.assert_not_called()
            self.assertEqual(service.read_text(),before)

    def test_cache_fix_bundle_updates_adapter_with_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);root,_=self.fixture(home)
            adapter=root/'training/aria_backend.py';adapter.write_text('# old adapter\n')
            bundle=home/'bundle';bundle.mkdir()
            replacement=(ROOT/'training/aria_backend.py').read_text()
            (bundle/'aria_backend.py').write_text(replacement)
            answers=[SimpleNamespace(stdout=''),SimpleNamespace(stdout='')]
            with patch('pathlib.Path.home',return_value=home),patch('sys.argv',['diagnostic',str(bundle)]),patch('subprocess.run',side_effect=answers),patch('os.kill') as kill,patch('os.chdir'),patch('os.execv',side_effect=ExecReached),patch.dict('os.environ',{},clear=False),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ExecReached):exec(compile(PAYLOAD,'launcher','exec'),{})
                kill.assert_not_called()
            self.assertEqual(adapter.read_text(),replacement)
            self.assertEqual(adapter.with_name('aria_backend.py.before-mlx-cache-fix').read_text(),'# old adapter\n')

if __name__=='__main__':unittest.main()
