#!/usr/bin/env python3
"""Small offline source repair for an already built Mac project; no weights/SDK download."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path


def verify_bundle(bundle):
    files=json.loads((bundle/'files.json').read_text())
    for name,digest in files.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('更新路径无效')
        path=bundle/'files'/relative
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('更新包校验失败：'+name)
    return files


def copy_with_backup(bundle,target,files):
    backup=target/'desktop/.update-backups'/('loop-guard-'+str(time.time_ns()))
    # Back up every existing file before changing any installed source.
    for name in files:
        old=target/name
        if old.exists():
            saved=backup/name;saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old,saved)
    for name in files:
        dst=target/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(bundle/'files'/name,dst)
    return backup


def installed(path):return (path/'desktop/build/CMakeCache.txt').is_file() and (path/'training/interval_note_backend.py').is_file()


def main():
    if sys.platform!='darwin':raise ValueError('此修复用于已构建过的 Mac 桌面项目。')
    bundle=Path(__file__).resolve().parent;files=verify_bundle(bundle)
    if subprocess.run(['pgrep','-x','Midi Studio'],stdout=subprocess.DEVNULL).returncode==0:raise ValueError('请先保存工程并退出 Midi Studio，再双击修复。')
    candidates=set()
    for root in (Path.home()/'Downloads',Path.home()/'Documents'):
        candidates.update(p.resolve() for p in root.glob('midi-predictor*') if installed(p))
    if len(sys.argv)>1:target=Path(sys.argv[1]).expanduser().resolve()
    elif len(candidates)==1:target=next(iter(candidates))
    else:target=Path(subprocess.check_output(['osascript','-e','POSIX path of (choose folder with prompt "选择已构建的 Midi Studio 原项目文件夹（内有 desktop 和 training）")'],text=True).strip())
    if not installed(target):raise ValueError('未找到已构建项目；没有修改文件。请选择原项目文件夹。')
    cmake=shutil.which('cmake') or str(target/'desktop/.tools/bin/cmake')
    if not Path(cmake).is_file():raise ValueError('未找到原项目的 CMake 工具；没有修改文件。')
    python=target/'.venv-aria/bin/python'
    if not python.is_file():raise ValueError('未找到原项目 AI 环境；没有修改文件。')
    subprocess.run([str(python),'-c','import torch,safetensors,mido'],check=True)
    # This small repair reuses the installed audio assets and trained weight.
    for name in ('training/weights/interval-note-v2.safetensors','desktop/vendor/tinysoundfont/tsf.h','public/soundfonts/GeneralUser-GS.sf2'):
        if not (target/name).is_file():raise ValueError('原项目缺少已有资源：'+name+'；没有修改文件。')
    backup=copy_with_backup(bundle,target,files);print('项目：',target,'\n备份：',backup,flush=True)
    subprocess.run([cmake,'--build',str(target/'desktop/build'),'--config','Release','--parallel','2'],check=True)
    ctest=Path(cmake).with_name('ctest')
    subprocess.run([str(ctest),'--test-dir',str(target/'desktop/build'),'-C','Release','--output-on-failure'],check=True)
    # Terminal opens the existing environment directly: no pip/model download or training.
    launcher=target/'启动同音保护AI.command'
    launcher.write_text('#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")"\necho "同音保护服务：保持此窗口打开；不安装依赖，不训练。"\n.venv-aria/bin/python -u -m training.desktop_service --backend note --replace-existing\n')
    launcher.chmod(0o755);subprocess.run(['open',str(launcher)],check=True)
    subprocess.run(['open',str(target/'desktop/build/MidiStudio_artefacts/Release/Midi Studio.app')],check=True)
    print('修复完成：同音保护默认开启，最多4次；无需重下权重或音源。',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:print('修复未完成：',exc,file=sys.stderr);sys.exit(1)
