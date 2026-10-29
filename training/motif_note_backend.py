"""Resident single-note semi-Markov engine, with replay-safe learned episode plans."""
import hashlib,json,threading,time
from pathlib import Path
from collections import OrderedDict
MODEL_ID='motif-plan-semi-markov-v1'
WEIGHT_SHA='31b0992ee5193e8997af5cadc7e73ccb5508026be4837fb3b1e5c3b3487607a8'
WEIGHT_BYTES=4395312
DECODER='posterior-episode-plan-v2'
DEFAULT_WEIGHTS=Path(__file__).parent/'weights/motif-plan-v1.safetensors'

def prepare(value):
 from .desktop_service import validate_project_request
 project,track=validate_project_request(value)
 if track['instrument']=='drums':raise ValueError('单音预测不支持鼓轨')
 source=sorted(track['notes'],key=lambda n:(n['start_beat'],n['pitch']));events=[];timing=[];n,d=project['numerator'],project['denominator'];mid=(n-1)*4+(2,4,8,16).index(d)+1;bar=n*96//d
 for previous,note in zip(source,source[1:]):
  if note['start_beat']<previous['start_beat']+previous['duration_beats']-1e-7:raise ValueError('当前轨道有重叠音符，请先分轨')
 for note in source:
  start=round(note['start_beat']*24);end=round((note['start_beat']+note['duration_beats'])*24);duration=end-start
  if duration<1:raise ValueError('音符短于1/24拍，不能无损读取')
  events.append((start,0,note['pitch'],duration,note['velocity']));timing.append([mid,start%bar])
 if any(b[0]<a[0]+a[3] for a,b in zip(events,events[1:])):raise ValueError('音符量化后重叠，未移动或合并原音符')
 return project,track,events,timing,max(n['start_beat']+n['duration_beats'] for n in source)

def full_key(track_id,notes,timing):return track_id,hashlib.sha256(json.dumps([notes,timing],separators=(',',':')).encode()).hexdigest()

class MotifNoteEngine:
 def __init__(self,path=DEFAULT_WEIGHTS):
  import torch
  from safetensors.torch import load_file
  from .motif_plan import MotifPlanModel
  path=Path(path)
  if not path.is_file() or path.stat().st_size!=WEIGHT_BYTES or hashlib.sha256(path.read_bytes()).hexdigest()!=WEIGHT_SHA:raise ValueError('动机模型权重缺失或校验不符，不会回退到随机模型')
  self.model=MotifPlanModel();self.model.load_state_dict(load_file(str(path)),strict=True);self.model.eval();self.model.duration_strategy='posterior';self.model.duration_seed=0;self.states=OrderedDict();self.lock=threading.Lock()
  self.info=dict(ready=True,model=MODEL_ID,sha256=WEIGHT_SHA,trained_steps=512,parameters=sum(p.numel() for p in self.model.parameters()),device='cpu',native_protocol=2,next_note_protocol=2,prediction_evidence=True,repetition_control=False,decoding_policy=DECODER,capabilities=['next_note'],conditioning='observed motif seed with up to64past notes; one source-trained episode duration and exit; one note exposed per call',music_quality_verified=False,minimum_mac_verified=False)
  from .temporal_note_model import features
  with torch.inference_mode():self.model(torch.tensor([features([(0,0,60,24,80)],[[14,0]],64)]),torch.tensor([1]))
 def generate(self,value):
  from .motif_plan import suggest,next_phase
  started=time.perf_counter();project,track,events,timing,end=prepare(value)
  policy=value.get('melody_policy',{})
  if not isinstance(policy,dict):raise ValueError('旋律条件格式无效')
  if policy.get('enabled',False):raise ValueError('动机模型使用学习到的计划，请先关闭附加旋律条件')
  if not self.lock.acquire(blocking=False):raise RuntimeError('音乐模型忙，请稍候')
  try:
   key=full_key(track['id'],events,timing);state=self.states.get(key);event,state=suggest(self.model,events,timing,state);gap=event[0]-events[-1][0]-events[-1][3];start=end+gap/24;duration=event[3]/24
   if start+duration>64*project['numerator']*4/project['denominator']+1e-7:raise ValueError('已到工程64小节范围末尾')
   next_key=full_key(track['id'],events+[event],timing+[next_phase(events[-1],timing[-1],gap)])
   for k in (key,next_key):self.states[k]=state;self.states.move_to_end(k)
   while len(self.states)>512:self.states.popitem(last=False)
   plan=dict(period=state['period'],total_length=state['plan']['total_length'],observed_age=state['observed_age'],inside=state['was_inside'],duration_policy=DECODER,maximum_repeat_count=None)
   return dict(kind='next_note',track_id=track['id'],notes=[dict(pitch=event[2],start_beat=start,duration_beats=duration,velocity=event[4])],model=self.info,context_notes=min(len(events),64),explanation=dict(context_pitches=[n[2] for n in events[-64:]],pitch_context_only=True,pitch_candidates=[],ranked_candidates=[],motif_plan=plan,selection='source-trained finite episode plan; one posterior duration chosen at episode seed, conditional learned exit; exactly one suggested event',repetition=dict(enabled=False,penalty_logits=0),loop_guard=dict(enabled=False,triggered=False),melody_policy=dict(enabled=False),constraints=dict(max_rest_beats=2,max_duration_beats=4,allow_repeated_pitch=True,max_consecutive_same_pitch=None)),request_ms=(time.perf_counter()-started)*1000,performance_certified=False,music_quality_verified=False)
  finally:self.lock.release()

# Reuse explicit legacy loading/routing. The new model is never named GRUv2.
from .interval_note_backend import NoteEngines
class MotifNoteEngines(NoteEngines):
 def __init__(self,cache,device='auto',path=DEFAULT_WEIGHTS,legacy_loader=None):
  self.interval=MotifNoteEngine(path);self.legacy=None;self.cache=Path(cache);self.device=device;self.legacy_loader=legacy_loader;self.lock=threading.Lock();self.info={**self.interval.info,'note_models':['interval','legacy'],'legacy_loaded':False}
