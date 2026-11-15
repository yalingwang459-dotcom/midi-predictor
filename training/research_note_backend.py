"""Explicit, pinned research checkpoints for Studio inspection, without output repairs."""
import hashlib,json,os,threading,time
from fractions import Fraction as Q
from pathlib import Path
from .research_model_pins import MANIFEST_SHA256
ROOT=Path(__file__).parent/'weights/studio-research'
def manifest():
    path=ROOT/'manifest.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=MANIFEST_SHA256:raise ValueError('研究模型清单校验失败，请重新安装完整检查包')
    return json.loads(path.read_text())
def prepare_history(value):
    from .desktop_service import validate_project_request
    project,track=validate_project_request(value)
    if track['instrument']=='drums':raise ValueError('研究补全需要有音高的旋律轨道')
    notes=sorted(track['notes'],key=lambda n:(n['start_beat'],n['pitch']))
    if any(b['start_beat']<=a['start_beat'] for a,b in zip(notes,notes[1:])):raise ValueError('当前轨道含同起点和弦；请分轨后检查单音预测，不会抽取最高音')
    meter=[project['numerator'],project['denominator']];bar=Q(meter[0]*4,meter[1]);history=[]
    for n in notes:
        onset=Q(str(n['start_beat']));duration=Q(str(n['duration_beats']))
        history.append(dict(pitch=n['pitch'],role='note_attack',onset_quarters=str(onset),meter=meter,bar_position_quarters=str(onset%bar),known_duration_quarters=str(duration),visible_local_duration_quarters=str(duration),visible_outgoing_tie=False))
    signature=(track['id'],tuple(meter),tuple((n['pitch'],n['start_beat'],n['duration_beats'],n['velocity']) for n in notes))
    return project,track,notes,history,signature
class ResearchNoteEngine:
    def __init__(self,profile):
        import torch
        from safetensors.torch import load_file
        from .observed_attack_progress import ObservedProgressModel
        from .visible_current_note import VisibleCurrentModel
        self.manifest=manifest();spec=self.manifest['profiles'].get(profile)
        if spec is None:raise ValueError('未知研究模型')
        path=ROOT/spec['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:raise ValueError('研究权重校验失败；不会使用随机权重或自动换模型')
        args=[len(self.manifest[k]) for k in ('durations','waits','deltas')]
        self.model=ObservedProgressModel(*args,spec['kind']=='progress') if spec['input_width']==36 else VisibleCurrentModel(*args,True)
        self.model.load_state_dict(load_file(str(path)),strict=True);self.model.eval();self.lock=threading.Lock();self.signature=None;self.cache=None;self.logits=None
        self.info=dict(ready=True,model=profile,sha256=spec['sha256'],trained_steps=spec['trained_steps'],research_protocol=1,next_note_protocol=3,prediction_evidence=True,repetition_control=False,music_quality_verified=False,performance_certified=False,device='cpu',stage=spec['stage'],seed=spec['seed'],parameters=spec['parameters'],conditioning='All actual notes on selected track in chronological order; MIDI flat durations; raw five-head argmax; no output repair',source_checkpoint_sha256=spec['source_sha256'])
    def generate(self,value):
        import torch
        from .attack_onset_delta import decode_onset_candidate
        policy=value.get('melody_policy') or {}
        if not isinstance(policy,dict):raise ValueError('旋律条件格式无效')
        if value.get('loop_guard',False) or value.get('reduce_repetition',False) or policy.get('enabled',False):raise ValueError('研究检查使用原始预测，请关闭同音保护和旋律条件')
        project,track,notes,history,signature=prepare_history(value)
        if not self.lock.acquire(blocking=False):raise RuntimeError('研究模型忙，请稍后重试')
        started=time.perf_counter()
        try:
            with torch.inference_mode():
                if self.signature==signature:mode='unchanged_context'
                elif self.signature and self.signature[:2]==signature[:2] and len(signature[2])>len(self.signature[2]) and signature[2][:len(self.signature[2])]==self.signature[2]:
                    mode='appended_context'
                    for event in history[len(self.signature[2]):]:self.cache,self.logits=self.model.cache_advance(self.cache,event)
                else:mode='rebuilt_context';self.cache,self.logits=self.model.cache_init(history)
                self.signature=signature;classes=[int(z[0].argmax()) for z in self.logits];current=self.cache['event']
                candidate=decode_onset_candidate(classes,dict(pitch=current['pitch'],is_grace=False,pending_tie=True,onset_quarters=current['onset_quarters']),self.manifest['durations'],self.manifest['waits'],self.manifest['deltas'])
                if candidate['onset_quarters'] is None:raise ValueError('模型原始输出为尚未支持时间的倚音，本次未提供音符；没有替换成其他音')
                start=float(Q(candidate['onset_quarters']));duration=float(Q(candidate['notated_duration_quarters']))
                if start+duration>64*project['numerator']*4/project['denominator']+1e-8:raise ValueError('模型原始输出超出64小节工程范围，未裁剪或换音')
                p=self.logits[0][0].softmax(-1);absolute=torch.arange(255)-127+current['pitch'];valid=(absolute>=0)&(absolute<=127);indices=torch.arange(255)[valid];top=p[valid].topk(5);candidates=[dict(pitch=int(absolute[indices[i]]),probability=float(prob)) for i,prob in zip(top.indices,top.values)]
            end=notes[-1]['start_beat']+notes[-1]['duration_beats'];overlap=start<end-1e-8
            return dict(kind='next_note',track_id=track['id'],notes=[dict(pitch=candidate['pitch'],start_beat=start,duration_beats=duration,velocity=notes[-1]['velocity'])],model=self.info,context_notes=len(notes),request_ms=(time.perf_counter()-started)*1000,performance_certified=False,music_quality_verified=False,research_raw_timing=True,explanation=dict(context_pitches=[n['pitch'] for n in notes[-8:]],pitch_candidates=candidates,pitch_context_only=True,research=True,raw_classes=classes,selection='raw five-head argmax; no caps, reranking or repetition correction',backend_mode=mode,observed_attacks=len(history),timing_overlap=overlap,velocity='copied from last observed note; not trained',loop_guard=dict(enabled=False),melody_policy=dict(enabled=False)))
        finally:self.lock.release()
class ResearchEngines:
    supports_accompaniment=True
    def __init__(self,cache,device='auto'):
        self.arranger=None;self.arranger_lock=threading.Lock();self.audio=None;self.models={};self.lock=threading.Lock();self.cache=cache;self.device=device;self.old=None;self.spec=manifest();engine=ResearchNoteEngine(self.spec['default']);self.models[self.spec['default']]=engine
        self.info={**engine.info,'audio_melody_protocol':1,'multitrack_protocol':1,'supports_accompaniment':True,'multitrack_loaded':False,'instance_pid':os.getpid(),'project_root':str(Path(__file__).resolve().parents[1]),'note_models':list(self.spec['profiles'])+['interval','legacy']}
    def arrange(self,value):
        # Validate before importing/downloading the independent large model.
        from .multitrack_backend import prepare_accompaniment,MultitrackEngine,download_model
        task=value['task']
        if task=='analyze_harmony':
            return dict(kind='harmony',harmony=prepare_accompaniment(value)['harmony'])
        if task=='arrange_melody':
            from .melody_arranger import prepare_melody_arrangement
            prepare_melody_arrangement(value)
        else:prepare_accompaniment(value)
        if not self.arranger_lock.acquire(blocking=False):raise RuntimeError('多乐器模型正在准备或编配，请等待；原工程保留')
        try:
            if self.arranger is None:
                print('准备独立多乐器模型：复用缓存；首次缺少时下载约468MB，不加载Aria，不训练。',flush=True)
                try:
                    try:config,weights=download_model(self.cache,local_only=True)
                    except Exception:config,weights=download_model(self.cache)
                except Exception as error:raise ValueError('多乐器模型下载或校验失败，请检查网络后重试；单音预测和原工程保留。详见desktop/research-ai.log') from error
                self.arranger=MultitrackEngine(config,weights,self.device)
                self.info['multitrack_loaded']=True
                self.info['multitrack']=self.arranger.info
            return self.arranger.generate(value)
        finally:self.arranger_lock.release()
    def generate(self,value):
        if isinstance(value,dict) and value.get('task') in ('accompany','arrange_melody','analyze_harmony'):return self.arrange(value)
        if isinstance(value,dict) and value.get('task')=='transcribe_audio':
            with self.lock:
                if self.audio is None:
                    from .audio_melody import AudioMelody
                    self.audio=AudioMelody()
            return self.audio.generate(value)
        if not isinstance(value,dict) or value.get('task','next_note')!='next_note':raise ValueError('此后台支持单音预测、音频转写和多乐器编配；不支持整段钢琴续写')
        choice=value.get('note_model',self.spec['default'])
        with self.lock:
            if choice in ('interval','legacy'):
                if self.old is None:
                    from .interval_note_backend import NoteEngines
                    self.old=NoteEngines(self.cache,self.device)
                engine=self.old
            elif choice in self.spec['profiles']:
                if choice not in self.models:self.models[choice]=ResearchNoteEngine(choice)
                engine=self.models[choice]
            else:raise ValueError('未知单音模型；未自动换成其他模型')
        return engine.generate(value)
