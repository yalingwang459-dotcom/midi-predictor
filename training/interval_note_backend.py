"""Resident CPU inference from pinned learned tensors; exactly one note per call."""
import hashlib
import math
import threading
import time
from pathlib import Path

MODEL_ID='interval-note-gru-v2'
WEIGHT_SHA='e7206395b721e41594ed03d0c51a4b50f4974ac68ecff32d515f4e35b35de1d7'
WEIGHT_BYTES=1765100
DEFAULT_WEIGHTS=Path(__file__).parent/'weights/interval-note-v2.safetensors'


def prepare_interval(value):
    from .desktop_service import validate_project_request
    project,track=validate_project_request(value)
    if (project['numerator'],project['denominator'])!=(4,4) or track['instrument']=='drums':
        raise ValueError('新模型暂支持4/4拍单旋律乐器轨，不能选择鼓轨')
    notes=sorted(track['notes'],key=lambda n:(n['start_beat'],n['pitch']))[-16:]
    for previous,note in zip(notes,notes[1:]):
        if note['start_beat']<previous['start_beat']+previous['duration_beats']-1e-6:
            raise ValueError('新模型训练的是单旋律；当前轨道有重叠音符，请分轨或选择原模型')
    end=max(n['start_beat']+n['duration_beats'] for n in track['notes'])
    remaining=256-end
    if remaining<1/24:raise ValueError('已到工程末尾，无法再添加完整音符')
    origin=notes[0]['start_beat']
    events=[(round((n['start_beat']-origin)*24),0,n['pitch'],max(1,round(n['duration_beats']*24)),min(15,(n['velocity']-1)//8)*8+4) for n in notes]
    return track,events,end,remaining


class IntervalNoteEngine:
    def __init__(self,path=DEFAULT_WEIGHTS):
        import torch
        from safetensors.torch import load_file
        from .interval_note_model import IntervalNoteModel,features
        path=Path(path)
        if not path.is_file() or path.stat().st_size!=WEIGHT_BYTES or hashlib.sha256(path.read_bytes()).hexdigest()!=WEIGHT_SHA:
            raise ValueError('新模型权重缺失或校验不符；请安装完整更新包，不会自动训练或使用随机权重')
        self.model=IntervalNoteModel();self.model.load_state_dict(load_file(str(path)),strict=True);self.model.eval()
        self.lock=threading.Lock()
        self.info=dict(ready=True,model=MODEL_ID,sha256=WEIGHT_SHA,parameters=440849,trained_steps=2220,
            device='cpu',capabilities=['next_note'],next_note_protocol=2,prediction_evidence=True,repetition_control=True,loop_guard_protocol=1,
            conditioning='last 16 actual notes; learned interval/rhythm GRU; no future input',
            training_scope='CC0 classical string quartet staff excerpts',music_quality_verified=False)
        # Prime the real model; no synthetic material is used for training.
        with torch.inference_mode():self.model(torch.tensor([features([(0,0,60,12,80)])]))

    def generate(self,value):
        import torch
        from .interval_note_model import features
        from .next_note import repetition_adjustment
        from .note_loop_guard import apply_loop_guard
        started=time.perf_counter();track,events,end,remaining=prepare_interval(value)
        from .melody_policy import validate_policy,apply_policy,evidence
        policy=validate_policy(value.get('melody_policy'))
        last=events[-1][2];pitches=[e[2] for e in events]
        policy_pitches=[n['pitch'] for n in sorted(track['notes'],key=lambda n:(n['start_beat'],n['pitch']))][-64:]
        from .note_repetition import project_note_events,connected_pitches,touching
        policy_events=project_note_events(track['notes'])
        _,run,penalty=repetition_adjustment(policy_pitches,value.get('reduce_repetition',False),notes=policy_events)
        if not self.lock.acquire(blocking=False):raise RuntimeError('新模型忙，请稍候')
        try:
            with torch.inference_mode():
                pitch_logits,gap_logits,duration_logits,velocity_logits=self.model(torch.tensor([features(events)],dtype=torch.long))
                # Collapse offset logits onto 128 legal absolute MIDI pitches.
                offsets=torch.arange(128)-last+127
                scores=pitch_logits[0,offsets].float();raw=torch.softmax(scores,dim=-1)
                max_gap=min(48,math.floor((remaining-1/24)*24+1e-6))
                gap=int(gap_logits[0,:max_gap+1].argmax().item());start=end+gap/24
                _,run,penalty=repetition_adjustment(policy_pitches,value.get('reduce_repetition',False),notes=policy_events,next_start=start*24)
                connected=connected_pitches(policy_events) if touching(policy_events[-1],(start*24,0,last,1,1)) else []
                adjusted,reasons=apply_policy(scores,connected,policy)
                if penalty:adjusted[last]-=penalty
                adjusted,loop_guard=apply_loop_guard(adjusted,policy_pitches,value.get('loop_guard',True),notes=policy_events,next_start=start*24)
                weights=torch.softmax(adjusted,dim=-1)
                chosen=int(adjusted.argmax().item())
                max_duration=min(96,math.floor((256-start)*24+1e-6))
                duration=1+int(duration_logits[0,1:max_duration+1].argmax().item())
                velocity=min(127,int(velocity_logits[0].argmax().item())*8+4)
                top=raw.topk(5);ranked=weights.topk(min(5,int(torch.isfinite(adjusted).sum().item())))
                candidates=[dict(pitch=i,probability=p) for i,p in zip(top.indices.tolist(),top.values.tolist())]
                ranks=[dict(pitch=i,weight=p,raw_probability=float(raw[i].item())) for i,p in zip(ranked.indices.tolist(),ranked.values.tolist())]
            return dict(kind='next_note',track_id=track['id'],notes=[dict(pitch=chosen,start_beat=start,duration_beats=duration/24,velocity=velocity)],
                model=self.info,context_notes=len(events),
                explanation=dict(context_pitches=pitches,pitch_candidates=candidates,ranked_candidates=ranks,
                    melody_policy=evidence(policy_pitches,policy,reasons,chosen,int(raw.argmax().item()),events=policy_events),
                    pitch_context_only=True,pitch_conditioning='previous actual notes only; independent next-event heads',
                    selection='highest legal model score after visible preferences and opt-out same-pitch loop guard',loop_guard=loop_guard,
                    repetition=dict(enabled=value.get('reduce_repetition',False),run_length=run,penalty_logits=penalty),
                    constraints=dict(max_rest_beats=2,max_duration_beats=4,allow_repeated_pitch=True,max_consecutive_same_pitch=4 if loop_guard['enabled'] else None)),
                request_ms=(time.perf_counter()-started)*1000,performance_certified=False,
                decoding='one learned forward pass -> exactly one note; 1/24 beat; valid time/duration masks',music_quality_verified=False)
        finally:self.lock.release()


class NoteEngines:
    """Small model is resident; legacy weights load only after explicit selection.
    No silent fallback: failed loading/invalid model choice returns an error.
    """
    supports_accompaniment=True
    def __init__(self,cache,device='auto',legacy_loader=None):
        self.interval=IntervalNoteEngine();self.legacy=None;self.cache=Path(cache);self.device=device
        self.legacy_loader=legacy_loader;self.lock=threading.Lock()
        self.info={**self.interval.info,'note_models':['interval','legacy'],'legacy_loaded':False}
    def generate(self,value):
        if not isinstance(value,dict):raise ValueError('音乐请求须为对象')
        task=value.get('task','next_note');choice=value.get('note_model','interval')
        if task not in ('next_note','accompany','arrange_melody','analyze_harmony'):raise ValueError('单音服务不支持此任务；整段钢琴续写请使用原完整AI服务')
        if task=='analyze_harmony':
            from .multitrack_backend import prepare_accompaniment
            return dict(kind='harmony',harmony=prepare_accompaniment(value)['harmony'])
        if choice not in ('interval','legacy'):raise ValueError('未知单音预测模型，不会自动切换')
        if task=='next_note' and choice=='interval':return self.interval.generate(value)
        if not self.lock.acquire(blocking=False):raise RuntimeError('原模型正在载入或预测，请稍候；可以切换新模型')
        try:
            if self.legacy is None:
                if self.legacy_loader:self.legacy=self.legacy_loader()
                else:
                    from .multitrack_backend import MultitrackEngine,download_model
                    try:config,weights=download_model(self.cache,local_only=True)
                    except Exception as error:raise ValueError('原模型缓存不可用；请先运行“启动多乐器AI.command”完成原模型下载，再启动本服务。新模型仍可使用。') from error
                    self.legacy=MultitrackEngine(config,weights,self.device)
                self.info['legacy_loaded']=True
            return self.legacy.generate(value)
        finally:self.lock.release()
