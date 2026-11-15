"""Small source/weight update with backup, automatic build-failure rollback and local launch."""
import argparse,hashlib,json,os,platform,shutil,signal,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
APP=Path('desktop/build/MidiStudio_artefacts/Release/Midi Studio.app')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def installed(p):return (p/'desktop/build-mac.sh').is_file() and (p/'desktop/.deps/JUCE/.git').is_dir()
def choose_root(source):
    if installed(source):return source
    matches=[]
    for parent in (Path.home()/'Downloads',Path.home()/'Documents'):
        try:
            if parent.is_dir():matches.extend(p for p in parent.iterdir() if p.is_dir() and installed(p))
        except OSError:pass
        if matches:break
    matches=sorted(set(p.resolve() for p in matches))
    if len(matches)==1:return matches[0]
    selected=subprocess.check_output(['osascript','-e','POSIX path of (choose folder with prompt "请选择原来已构建过的 Midi Studio 项目文件夹（里面有 desktop）")'],text=True).strip();target=Path(selected).resolve()
    if not installed(target):raise ValueError('未找到已构建项目；没有下载JUCE或覆盖工程，请选择原项目根文件夹')
    return target
def safe_path(root,name):
    relative=Path(name)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('更新路径无效')
    path=root/relative
    if not path.resolve().is_relative_to(root.resolve()):raise ValueError('更新路径指向项目外部')
    return path
def install(source,target):
    source,target=source.resolve(),target.resolve();payload=json.loads((source/'update-payload.json').read_text());files=payload['files']
    for name,sha in files.items():
        path=safe_path(source,name);dest=safe_path(target,name)
        if not path.is_file() or digest(path)!=sha:raise ValueError('更新包文件校验失败：'+name)
        if dest.exists() and not dest.is_file():raise ValueError('目标不是普通文件：'+name)
    if source==target:raise ValueError('请把检查包单独解压后更新原项目，便于保留回退备份')
    backup=target/'desktop/.update-backups'/('research-'+str(time.time_ns()));backup.mkdir(parents=True)
    state=dict(target=str(target),files={name:(target/name).exists() for name in files},app_existed=(target/APP).is_dir())
    for name,existed in state['files'].items():
        if existed:
            dest=backup/'files'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target/name,dest)
    if state['app_existed']:shutil.copytree(target/APP,backup/'original.app',symlinks=True)
    (backup/'state.json').write_text(json.dumps(state,indent=2))
    try:
        for name in files:
            dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,dest)
            if dest.suffix in ('.h','.cpp') or dest.name=='CMakeLists.txt':dest.touch()
    except Exception:restore(backup);raise
    return backup
def restore(backup):
    state=json.loads((backup/'state.json').read_text());target=Path(state['target'])
    for name,existed in state['files'].items():
        dest=safe_path(target,name)
        if existed:
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(backup/'files'/name,dest)
            if dest.suffix in ('.h','.cpp') or dest.name=='CMakeLists.txt':dest.touch()
        elif dest.is_file():dest.unlink()
    if state['app_existed']:
        if (target/APP).exists():shutil.rmtree(target/APP)
        shutil.copytree(backup/'original.app',target/APP,symlinks=True)
    elif (target/APP).is_dir():shutil.rmtree(target/APP)
def build_update(source,target,runner=subprocess.run):
    backup=install(source,target)
    try:runner(['bash',str(target/'desktop/build-mac.sh')],env={**os.environ,'STUDIO_OPEN_APP':'0'},check=True)
    except Exception:restore(backup);raise
    return backup
def python_for(target):
    audio_probe='import onnxruntime,scipy,soundfile,transformers,peft,accelerate,huggingface_hub,PIL,mido; assert transformers.__version__=="4.46.3" and peft.__version__=="0.13.2" and huggingface_hub.__version__=="0.36.0" and onnxruntime.__version__=="1.23.2" and scipy.__version__=="1.16.3" and soundfile.__version__=="0.13.1"'
    audio_packages=['onnxruntime==1.23.2','scipy==1.16.3','soundfile==0.13.1','numpy==2.2.6','mido==1.3.3','huggingface-hub==0.36.0','transformers==4.46.3','peft==0.13.2','accelerate==1.15.0','Pillow==11.3.0']
    for path in (target/'.venv-aria/bin/python',target/'.venv-studio-research/bin/python'):
        if path.is_file() and subprocess.run([str(path),'-c','import torch,safetensors; assert torch.__version__.split("+")[0]=="2.9.1"'],capture_output=True).returncode==0:
            if subprocess.run([str(path),'-c',audio_probe],capture_output=True).returncode:
                subprocess.run([str(path),'-m','pip','install',*audio_packages],check=True)
            return path
    candidate=None
    for name in ('python3.13','python3.12','python3.11','python3'):
        path=shutil.which(name)
        if path and subprocess.run([path,'-c','import sys; assert (3,11)<=sys.version_info[:2]<=(3,13)'],capture_output=True).returncode==0:candidate=path;break
    if not candidate:raise ValueError('需要Python3.11–3.13；原程序和备份保留')
    env=target/'.venv-studio-research';subprocess.run([candidate,'-m','venv',str(env)],check=True);python=env/'bin/python'
    subprocess.run([str(python),'-m','pip','install','torch==2.9.1','safetensors==0.6.2',*audio_packages],check=True);return python
def start_service(target):
    if not (target/'training/weights/studio-research/manifest.json').is_file():raise ValueError('请先双击“更新并打开研究Studio.command”安装检查包')
    python=python_for(target);log=target/'desktop/research-ai.log'
    with log.open('ab') as stream:process=subprocess.Popen([str(python),'-u','-m','training.desktop_service','--backend','research','--replace-existing'],cwd=target,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'HF_HUB_DISABLE_XET':'1'})
    (target/'desktop/research-ai.pid').write_text(str(process.pid))
    for _ in range(600):
        if process.poll() is not None:raise RuntimeError('研究服务未启动，请查看 '+str(log))
        try:
            with urllib.request.urlopen('http://127.0.0.1:54329/health',timeout=1) as response:info=json.load(response)
            if info.get('research_protocol')==1 and info.get('instance_pid')==process.pid:return
        except Exception:pass
        time.sleep(.2)
    process.terminate();raise RuntimeError('研究服务启动超时，请保留 '+str(log))
def stop_service(target):
    path=target/'desktop/research-ai.pid'
    if not path.exists():return
    pid=int(path.read_text());cmd=subprocess.run(['ps','-ww','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
    owned=False
    try:
        with urllib.request.urlopen('http://127.0.0.1:54329/health',timeout=2) as response:info=json.load(response)
        owned=info.get('instance_pid')==pid and info.get('project_root')==str(target.resolve())
    except Exception:pass
    if 'training.desktop_service' in cmd and '--backend research' in cmd and owned:
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    path.unlink(missing_ok=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch-only',action='store_true');parser.add_argument('--rollback',action='store_true');parser.add_argument('--stop-only',action='store_true');args=parser.parse_args()
    if platform.system()!='Darwin' or platform.machine()!='arm64':raise ValueError('此检查包面向Apple Silicon Mac；未修改文件')
    target=choose_root(ROOT);print('使用原项目：'+str(target),flush=True);pointer=target/'desktop/.update-backups/last-research.json'
    if not (args.launch_only or args.stop_only) and any(subprocess.run(['pgrep','-x',name],capture_output=True).returncode==0 for name in ('Midi Studio','MidiStudio')):raise ValueError('请先保存工程并退出Midi Studio，再运行更新或回退；尚未修改文件')
    if args.stop_only:
        stop_service(target);print('研究AI已停止，Studio工程和程序保留。');return
    if args.rollback:
        stop_service(target);backup=Path(json.loads(pointer.read_text())['backup']);restore(backup);print('已恢复备份程序和源文件；工程、JUCE和音源保留。');return
    if not args.launch_only:
        backup=build_update(ROOT,target);pointer.write_text(json.dumps(dict(backup=str(backup))));print('已备份原版：'+str(backup),flush=True)
    start_service(target);subprocess.run(['open','-n',str(target/APP)],check=True)
    print('研究检查版已打开。AI在后台运行，可关闭本终端；无需打开其他AI窗口。',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as error:print('未完成：'+str(error),file=sys.stderr);sys.exit(1)
