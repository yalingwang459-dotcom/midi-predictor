"""Resident, loopback-only music checkpoint service for the native desktop DAW.
No Qwen, network model, automatic training, random-initialized fallback or score writes.
"""
import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROGRAMS = dict(piano=0, epiano=4, strings=48, bass=32, guitar=24, flute=73, synth=81, pad=89, drums=128)
ROLES = {'melody', 'counter', 'accompaniment', 'bass', 'drums'}


def numeric(value, low, high):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high


def validate_project_request(value):
    if not isinstance(value, dict):
        raise ValueError('续写请求须为对象')
    project = value.get('project', {})
    if not isinstance(project, dict) or project.get('version') != 1:
        raise ValueError('工程格式无效')
    tempo, n, d = project.get('tempo'), project.get('numerator'), project.get('denominator')
    if not numeric(tempo, 20, 300) or type(n) is not int or not 1 <= n <= 16 or d not in (2, 4, 8, 16):
        raise ValueError('速度或拍号无效')
    tracks = project.get('tracks')
    if not isinstance(tracks, list) or not 1 <= len(tracks) <= 16:
        raise ValueError('轨道数量无效')
    ids, total = set(), 0
    for t in tracks:
        if not isinstance(t, dict) or not isinstance(t.get('id'), str) or t['id'] in ids or t.get('instrument') not in PROGRAMS or t.get('role') not in ROLES:
            raise ValueError('轨道标识、角色或音色无效')
        ids.add(t['id'])
        notes = t.get('notes')
        if not isinstance(notes, list):
            raise ValueError('音符列表无效')
        total += len(notes)
        if total > 10000:
            raise ValueError('工程最多10000个音符')
        for note in notes:
            if not isinstance(note, dict) or type(note.get('pitch')) is not int or not 0 <= note['pitch'] <= 127 or type(note.get('velocity')) is not int or not 1 <= note['velocity'] <= 127 or not numeric(note.get('start_beat'), 0, 4096) or not numeric(note.get('duration_beats'), 1/960, 4096):
                raise ValueError('音符音高、力度或时间无效')
    selected = next((t for t in tracks if t['id'] == value.get('selected_track_id')), None)
    if not selected or not selected['notes']:
        raise ValueError('请先选中有音符的声部，再点击 AI 续写')
    return project, selected


def prepare_request(value, *, solo=False):
    # Pure validation/serialization; the model libraries load only when a checkpoint is supplied.
    from .tokenizer import prefix, encode_events, tid, TPB, MAX_TICKS
    project, selected = validate_project_request(value)
    tempo, n, d = project['tempo'], project['numerator'], project['denominator']
    tracks = project['tracks']
    bars = value.get('bars', 1)
    if type(bars) is not int or bars not in (1, 2):
        raise ValueError('本版续写范围为1或2小节')
    bar = n * 4 / d
    last = max(note['start_beat'] + note['duration_beats'] for note in selected['notes'])
    start = math.ceil((last - 1e-8) / bar) * bar
    span = bars * bar
    if start + span > 64 * bar:
        raise ValueError('续写后不能超过64小节')
    length = round(span * 2 * TPB)
    if not 1 <= length <= MAX_TICKS:
        raise ValueError('当前拍号的续写窗口超出模型词表')
    context_start = start - span
    relevant = [selected] + [t for t in tracks if t is not selected and any(note['start_beat'] < start and note['start_beat'] + note['duration_beats'] > context_start for note in t['notes'])]
    if solo:
        relevant = [selected]
    if len(relevant) > 5:
        raise ValueError('当前音乐模型最多参考5个声部；没有静默丢弃其他声部，请先减少上下文轨道')
    record = {'length_ticks': length, 'tempo': tempo, 'meter': [n, d], 'tracks': [dict(program=PROGRAMS[t['instrument']], role=t['role']) for t in relevant]}
    events = []
    for i, track in enumerate(relevant):
        for note in track['notes']:
            if note['start_beat'] >= start or note['start_beat'] + note['duration_beats'] <= context_start:
                continue
            a = max(0, round((note['start_beat'] - context_start) * TPB))
            b = min(length // 2, round((note['start_beat'] + note['duration_beats'] - context_start) * TPB))
            if b > a:
                events.append((a, i, note['pitch'], b-a, note['velocity']))
    if not any(e[1] == 0 for e in events):
        raise ValueError('旋律末尾的上下文窗口没有音符')
    tokens = prefix(record, 'CONTINUE') + encode_events(events) + [tid('TARGET')]
    seed = value.get('seed', 42)
    if type(seed) is not int or not 0 <= seed <= 2147483644:
        raise ValueError('生成种子无效')
    return {'row': {'tokens': tokens, 'target_start': len(tokens), 'task': 'CONTINUE'},
            'start': start, 'end': start + span, 'context_start': context_start,
            'track_id': selected['id'], 'seed': seed, 'meter': [n, d], 'track_ids': [t['id'] for t in relevant]}


def convert_result(prepared, header, events):
    from .tokenizer import TPB
    if not events:
        raise ValueError('模型未返回续写音符')
    notes = []
    for pos, track, pitch, duration, velocity in events:
        if track != 0:
            raise ValueError('模型返回了非选中声部；拒绝丢弃或偷偷写入其他轨道')
        note = dict(pitch=pitch, start_beat=prepared['context_start'] + pos / TPB,
                    duration_beats=duration / TPB, velocity=velocity)
        if not (type(pitch) is int and 0 <= pitch <= 127 and 1 <= velocity <= 127 and duration > 0 and note['start_beat'] >= prepared['start'] - 1e-6 and note['start_beat'] + note['duration_beats'] <= prepared['end'] + 1e-6):
            raise ValueError('模型输出超出续写范围')
        notes.append(note)
    notes.sort(key=lambda note: (note['start_beat'], note['pitch']))
    last_end = {}
    for note in notes:
        if last_end.get(note['pitch'], -1) > note['start_beat'] + 1e-6:
            raise ValueError('模型生成同音高重叠音符；本次未接受，请重试或评估权重')
        last_end[note['pitch']] = note['start_beat'] + note['duration_beats']
    return {'track_id': prepared['track_id'], 'notes': notes,
            'start_beat': prepared['start'], 'end_beat': prepared['end'],
            'timing': header['timing'], 'context_track_ids': prepared['track_ids'],
            'condition_quantization': '1/24 quarter-note beat; original score unchanged',
            'music_quality_verified': False}


class CheckpointEngine:
    def __init__(self, path, device='auto'):
        from .predict import load_checkpoint
        self.model, checkpoint, self.device = load_checkpoint(path, device)
        self.info = {'ready': True, 'model': 'music-event-transformer', 'checkpoint': Path(path).name,
                     'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                     'trained_steps': checkpoint['step'], 'device': str(self.device), 'music_quality_verified': False}
        self.lock = threading.Lock()

    def generate(self, value):
        from .predict import predict
        prepared = prepare_request(value)
        if len(prepared['row']['tokens']) + 6 > self.model.cfg.context:
            raise ValueError('音乐上下文超出模型容量；请减少窗口内音符或声部')
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('音乐模型忙，请等待当前任务结束')
        try:
            header, events = predict(self.model, prepared['row'], self.device, seed=prepared['seed'],
                                     max_events=128, allowed_tracks=[0])
            result = convert_result(prepared, header, events)
            result['model'] = self.info
            return result
        finally:
            self.lock.release()


class StudioEngines:
    supports_accompaniment=True
    def __init__(self,piano,multitrack):
        self.piano=piano;self.multitrack=multitrack
        self.info={**piano.info,'multitrack':multitrack.info,'native_protocol':2,'melody_arranger':True,'next_note_protocol':1,'prediction_evidence':True,'repetition_control':True}
        self.lock=threading.Lock()
    def generate(self,value):
        if not isinstance(value,dict):raise ValueError('音乐请求须为对象')
        task=value.get('task','continue')
        if task=='analyze_harmony':
            from .multitrack_backend import prepare_accompaniment
            prepared=prepare_accompaniment(value)
            return {'kind':'harmony','harmony':prepared['harmony']}
        if task not in ('continue','accompany','arrange_melody','next_note'):raise ValueError('音乐任务无效')
        if not self.lock.acquire(blocking=False):raise RuntimeError('音乐模型忙，请等待当前任务完成')
        try:return (self.multitrack if task in ('accompany','arrange_melody','next_note') else self.piano).generate(value)
        finally:self.lock.release()


def make_server(engine, port=54329):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def reply(self, status, value):
            payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def permitted(self):
            host = self.headers.get('Host', '').split(':')[0]
            return host in ('127.0.0.1', 'localhost') and not self.headers.get('Origin')
        def do_GET(self):
            if not self.permitted():
                return self.reply(403, {'error': '仅接受本机桌面程序请求'})
            if self.path != '/health':
                return self.reply(404, {'error': '接口不存在'})
            self.reply(200, engine.info)
        def do_POST(self):
            if not self.permitted() or self.headers.get('X-Studio-Client') != 'native-v1':
                return self.reply(403, {'error': '仅接受本机桌面程序请求'})
            if self.path != '/continue':
                return self.reply(404, {'error': '接口不存在'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2_000_000:
                    raise ValueError('请求体为空或超过2MB')
                self.connection.settimeout(15)
                value = json.loads(self.rfile.read(length))
                if isinstance(value,dict) and value.get('task') in ('accompany','arrange_melody') and not getattr(engine,'supports_accompaniment',False):
                    raise ValueError('当前服务只支持钢琴续写；请启动0.3.2版多乐器AI服务')
                started = time.perf_counter()
                result = engine.generate(value)
                result['request_ms'] = (time.perf_counter()-started)*1000
                self.reply(200, result)
            except ValueError as e:
                self.reply(422, {'error': str(e)})
            except RuntimeError as e:
                self.reply(503, {'error': str(e)})
            except Exception as error:
                # Keep the real traceback in the local service terminal. Do not
                # log the request body, project notes, environment or weights.
                traceback.print_exc()
                self.reply(500, {'error': f'音乐模型推理失败（{type(error).__name__}）；原工程未改动。请查看AI服务终端末尾错误。'})
    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def replace_existing_service(port):
    """Only the identified listener running this module may be replaced."""
    args=['lsof','-nP','-t',f'-iTCP:{port}','-sTCP:LISTEN']
    result=subprocess.run(args,capture_output=True,text=True)
    pids=sorted(set(result.stdout.split()))
    for pid in pids:
        command=subprocess.run(['ps','-ww','-p',pid,'-o','command='],capture_output=True,text=True).stdout
        if 'training.desktop_service' not in command.split() or int(pid)==os.getpid():
            raise ValueError(f'端口{port}被其他程序占用，未停止该程序：PID {pid}')
    for pid in pids:
        try:os.kill(int(pid),signal.SIGTERM)
        except ProcessLookupError:pass
    for _ in range(50):
        if not subprocess.run(args,capture_output=True,text=True).stdout.strip():return
        time.sleep(.1)
    raise ValueError('原AI服务尚未退出，未强制终止，请保留当前提示')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--backend', choices=['checkpoint', 'aria', 'studio', 'note', 'motif', 'research'], default='checkpoint')
    parser.add_argument('--cache', default=str(Path(__file__).parent/'runs/aria-cache'))
    parser.add_argument('--port', type=int, default=54329)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--replace-existing',action='store_true')
    args = parser.parse_args()
    try:
        if args.backend == 'research':
            import torch
            torch.set_num_threads(1)
            from .research_note_backend import ResearchEngines
            engine=ResearchEngines(Path(args.cache).parent/'multitrack-cache',args.device)
        elif args.backend == 'motif':
            import torch
            torch.set_num_threads(1)
            from .motif_note_backend import MotifNoteEngines,DEFAULT_WEIGHTS
            engine=MotifNoteEngines(Path(args.cache).parent/'multitrack-cache',args.device,path=args.checkpoint or DEFAULT_WEIGHTS)
        elif args.backend == 'note':
            import torch
            torch.set_num_threads(2)
            from .interval_note_backend import NoteEngines
            engine=NoteEngines(Path(args.cache).parent/'multitrack-cache',args.device)
        elif args.backend in ('aria','studio'):
            import platform
            if platform.system() != 'Darwin' or platform.machine() != 'arm64':
                raise ValueError('Aria MLX需要Apple Silicon Mac，未自动下载或启动其他模型')
            from .aria_backend import AriaEngine, download_checkpoint
            path, revision = (args.checkpoint, None) if args.checkpoint else download_checkpoint(args.cache)
            engine = AriaEngine(path, revision)
            if args.backend == 'studio':
                from .multitrack_backend import MultitrackEngine, download_model
                config_path,weight_path=download_model(Path(args.cache).parent/'multitrack-cache')
                engine=StudioEngines(engine,MultitrackEngine(config_path,weight_path,args.device))
        else:
            if not args.checkpoint or not Path(args.checkpoint).is_file():
                raise ValueError('找不到训练权重，不会自动训练或回退到随机模型')
            engine = CheckpointEngine(args.checkpoint, args.device)
    except Exception as e:
        parser.error('模型加载失败：' + str(e))
    print('音乐模型已加载：' + json.dumps(engine.info, ensure_ascii=False), flush=True)
    if args.replace_existing:
        replace_existing_service(args.port)
    server = make_server(engine, args.port)
    print('桌面 AI 已就绪，监听本机端口 ' + str(server.server_port) + '；保持此窗口打开。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
