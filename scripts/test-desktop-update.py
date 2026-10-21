"""Regression for extracted source timestamps leaving stale native objects."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import contextlib
import io
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
UPDATER = (ROOT / '更新已有桌面版.command').read_text()
PAYLOAD = UPDATER.split("<<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
FILES = next(ast.literal_eval(node.value) for node in ast.parse(PAYLOAD).body
             if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'files' for t in node.targets))
for node in ast.parse(PAYLOAD).body:
    if isinstance(node,ast.AugAssign) and isinstance(node.target,ast.Name) and node.target.id=='files':
        FILES+=ast.literal_eval(node.value)
OLD_TIME = 315532800


class NativeUpdateTests(unittest.TestCase):
    def payload(self, root):
        for relative in FILES:
            file = root / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text('// fixture\n')
            os.utime(file, (OLD_TIME, OLD_TIME))

    def update(self, source, target):
        subprocess.run(['python3', '-c', PAYLOAD, str(source), str(target)],
                       check=True, capture_output=True, text=True)

    def test_backup_refresh_and_user_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root/'source'; target = root/'target'
            self.payload(source); self.payload(target)
            original = target/'desktop/src/ProjectIO.cpp'
            original.write_text('// old implementation\n')
            user_file = target/'user-song.json'; user_file.write_text('keep this score')
            self.update(source, target)
            self.assertEqual(original.read_bytes(), (source/'desktop/src/ProjectIO.cpp').read_bytes())
            self.assertGreater(original.stat().st_mtime, OLD_TIME)
            backups = list((target/'desktop/.update-backups').glob('*/desktop/src/ProjectIO.cpp'))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(), '// old implementation\n')
            self.assertEqual(user_file.read_text(), 'keep this score')

    def test_same_folder_still_refreshes_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.payload(root)
            self.update(root, root)
            self.assertGreater((root/'desktop/src/ProjectIO.cpp').stat().st_mtime, OLD_TIME)
            self.assertFalse((root/'desktop/.update-backups').exists())

    def test_incremental_link_recovers_from_stale_implementation(self):
        # Exercise a real compiler/linker, not just timestamp assertions.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root/'source'; target = root/'target'
            self.payload(source); self.payload(target)
            impl = target/'desktop/src/ProjectIO.cpp'
            main = target/'desktop/src/Main.cpp'
            impl.write_text('int legacy(){return 0;}\n')
            main.write_text('int legacy(); int main(){return legacy();}\n')
            (root/'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.22)\nproject(UpdateLink LANGUAGES CXX)\n'
                'add_executable(probe target/desktop/src/Main.cpp target/desktop/src/ProjectIO.cpp)\n')
            def build(*args):
                return subprocess.run(['cmake', *args], cwd=root, capture_output=True, text=True)
            self.assertEqual(build('-S', '.', '-B', 'build').returncode, 0)
            self.assertEqual(build('--build', 'build').returncode, 0)
            new_impl = source/'desktop/src/ProjectIO.cpp'
            new_main = source/'desktop/src/Main.cpp'
            new_impl.write_text('int legacy(){return 0;} int projectJson(){return 0;}\n')
            new_main.write_text('int projectJson(); int main(){return projectJson();}\n')
            for file in (new_impl, new_main): os.utime(file, (OLD_TIME, OLD_TIME))
            shutil.copy2(new_impl, impl); shutil.copy2(new_main, main)
            main.touch()  # New caller compiles while implementation object stays stale.
            broken = build('--build', 'build')
            self.assertNotEqual(broken.returncode, 0)
            self.assertIn('projectJson', broken.stderr + broken.stdout)
            self.update(source, target)
            fixed = build('--build', 'build')
            self.assertEqual(fixed.returncode, 0, fixed.stdout + fixed.stderr)
            self.assertEqual(subprocess.run([str(root/'build/probe')]).returncode, 0)


class ServiceRootTests(unittest.TestCase):
    code=(ROOT/'启动多乐器AI.command').read_text().split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    def installed(self,root):
        (root/'desktop/.deps/JUCE/.git').mkdir(parents=True)
        (root/'training').mkdir()
        (root/'training/multitrack_backend.py').touch()
        (root/'training/melody_arranger.py').touch()
    def select(self,home,current):
        with patch('pathlib.Path.home',return_value=home),patch('sys.argv',['launcher',str(current)]),contextlib.redirect_stdout(io.StringIO()):
            namespace={};exec(compile(self.code,'root-selector','exec'),namespace)
        return namespace['selected']
    def test_package_launcher_reuses_existing_project(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);original=home/'Downloads/midi-predictor-original';self.installed(original)
            package=home/'Downloads/多乐器编配0.3';package.mkdir()
            self.assertEqual(self.select(home,package),original)
    def test_current_installed_project_is_preferred(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);current=home/'project';self.installed(current)
            self.installed(home/'Downloads/midi-predictor-other')
            self.assertEqual(self.select(home,current),current)


class UpdateRootTests(unittest.TestCase):
    code=UPDATER.split("<<'TARGET_PY'\n",1)[1].split('\nTARGET_PY\n',1)[0]
    def installed(self,path):
        (path/'desktop/.deps/JUCE/.git').mkdir(parents=True)
        (path/'desktop/build-mac.sh').touch()
    def select(self,home,current):
        output=io.StringIO()
        with patch('pathlib.Path.home',return_value=home),patch('sys.argv',['updater',str(current)]),contextlib.redirect_stdout(output):
            exec(compile(self.code,'update-root','exec'),{})
        return output.getvalue().strip()
    def test_unique_built_project_is_detected_without_a_folder_dialog(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);project=home/'Downloads/midi-predictor-main';self.installed(project)
            self.assertEqual(self.select(home,home/'package'),str(project))
    def test_ambiguous_projects_require_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory)
            self.installed(home/'Downloads/midi-predictor-a');self.installed(home/'Documents/midi-predictor-b')
            self.assertEqual(self.select(home,home/'package'),'')
    def test_updating_inside_the_built_project_stays_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);project=home/'Documents/midi-predictor-main';self.installed(project)
            self.assertEqual(self.select(home,project),str(project))

if __name__ == '__main__':
    unittest.main()
