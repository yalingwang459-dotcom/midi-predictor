"""Experimental model-based accompaniment using verified SkyTNT multitrack weights.
Known melody events are injected chronologically; this is constrained decoding,
not native bidirectional infilling and not an Aria instrument remapping.
"""
import hashlib
import json
import math
from pathlib import Path
import threading
import time

REPOSITORY='skytnt/midi-model-tv2o-medium'
REVISION='0f8f265d4330f4e46527ac2313200254c5757f5f'
WEIGHT_SHA='82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83'
WEIGHT_BYTES=467701064
CONFIG_SHA='1f393e1e8c630ddc81a976348ee246549d613f0a117dc0622eed49918dfcb511'
NAMES={'piano':'钢琴伴奏','epiano':'电钢琴伴奏','guitar':'吉他','strings':'弦乐','bass':'低音','flute':'长笛','synth':'合成主音','pad':'氛围','drums':'鼓'}
RANGES={'bass':(28,60),'guitar':(40,88),'strings':(48,96),'flute':(60,96),'drums':(35,81)}


def checksum(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def download_model(cache, *, local_only=False):
    from huggingface_hub import hf_hub_download
    root=Path(cache);root.mkdir(parents=True,exist_ok=True)
    files=[]
    for name,digest,size in [('config.json',CONFIG_SHA,None),('model.safetensors',WEIGHT_SHA,WEIGHT_BYTES)]:
        path=Path(hf_hub_download(REPOSITORY,name,revision=REVISION,cache_dir=str(root),local_files_only=local_only))
        if (size and path.stat().st_size!=size) or checksum(path)!=digest:
            raise ValueError('多乐器模型文件校验失败，未加载随机参数')
        files.append(path)
    return files


def prepare_accompaniment(value):
    from .desktop_service import validate_project_request
    project,selected=validate_project_request(value)
    if project['numerator']!=4 or project['denominator']!=4:
        raise ValueError('多乐器试用版暂支持4/4拍；原工程保留')
    instruments=value.get('instruments',['guitar','bass','strings'])
    if not isinstance(instruments,list) or not 1<=len(instruments)<=4 or any(i not in NAMES for i in instruments) or len(set(instruments))!=len(instruments):
        raise ValueError('请选择1至4种不重复乐器')
    if len(project['tracks'])+len(instruments)>16:raise ValueError('新增伴奏后不能超过16轨')
    first=value.get('start_bar',1);bars=value.get('bars',2)
    if type(first) is not int or type(bars) is not int or first<1 or bars not in (1,2,4) or first-1+bars>64:
        raise ValueError('编配区间须为1、2或4小节，且不能超过64小节')
    start=(first-1)*4;end=start+bars*4
    source=[]
    for note in selected['notes']:
        a=max(start,note['start_beat']);b=min(end,note['start_beat']+note['duration_beats'])
        if b>a:source.append({**note,'start_beat':a,'duration_beats':b-a})
    if not source:raise ValueError('所选小节没有主旋律音符，请调整起始小节')
    if len(source)>256:raise ValueError('旋律窗口超过256个音符，请缩短区域')
    seed=value.get('seed',42)
    if type(seed) is not int or not 0<=seed<=2147483644:raise ValueError('随机种子无效')
    from .harmony import plan_harmony
    harmony=plan_harmony(source,start,end,value.get('chords'))
    guided=value.get('harmony_guidance',False)
    if type(guided) is not bool:raise ValueError('和声引导开关须为布尔值')
    return dict(project=project,selected=selected,source=source,instruments=instruments,start=start,end=end,seed=seed,harmony=harmony,guided=guided)


class MultitrackEngine:
    supports_accompaniment=True
    def __init__(self,config_path,weight_path,device='auto'):
        import torch
        from safetensors.torch import load_file
        from .vendor.skytnt.midi_model import MIDIModel,MIDIModelConfig
        if checksum(config_path)!=CONFIG_SHA or Path(weight_path).stat().st_size!=WEIGHT_BYTES or checksum(weight_path)!=WEIGHT_SHA:
            raise ValueError('多乐器模型版本或校验值不符，停止加载')
        if device=='auto':device='mps' if torch.backends.mps.is_available() else 'cpu'
        if device not in ('mps','cpu'):raise ValueError('多乐器后端只支持MPS或CPU')
        self.device=torch.device(device)
        config=MIDIModelConfig(**json.loads(Path(config_path).read_text()))
        self.model=MIDIModel(config)
        self.model.load_state_dict(load_file(str(weight_path)),strict=True)
        self.model.eval().to(self.device,dtype=torch.float32)
        self.tokenizer=self.model.tokenizer;self.lock=threading.Lock()
        self.info=dict(ready=True,model='midi-model-tv2o-medium',sha256=WEIGHT_SHA,
            repository=REPOSITORY,revision=REVISION,device=str(self.device),capabilities=['constrained_multitrack_accompaniment','next_note'],next_note_protocol=1,prediction_evidence=True,repetition_control=True,
            conditioning='optional whole-region heuristic harmony guides logits; melody events injected chronologically; per-bar part coverage/duration constraints; other original tracks preserved, not model conditions',music_quality_verified=False)

    def generate(self,value):
        if isinstance(value,dict) and value.get('task')=='next_note':
            from .next_note import generate
            if not self.lock.acquire(blocking=False):raise RuntimeError('模型忙')
            try:return generate(self,value)
            finally:self.lock.release()
        if isinstance(value,dict) and value.get('task')=='arrange_melody':
            from .melody_arranger import prepare_melody_arrangement
            prepared=prepare_melody_arrangement(value)
        else:prepared=prepare_accompaniment(value)
        if not self.lock.acquire(blocking=False):raise RuntimeError('多乐器模型忙，请等待当前任务完成')
        try:return self._generate(prepared)
        finally:self.lock.release()

    def _generate(self,p):
        import torch
        from transformers import DynamicCache
        from .desktop_service import PROGRAMS
        started=time.perf_counter();tok=self.tokenizer;model=self.model
        rich=p.get('rich',False)
        from .melody_arranger import MIX,POLYPHONY,RANGES as RICH_RANGES
        maximum_events=1024 if rich else 256
        rng=torch.Generator(device='cpu').manual_seed(p['seed'])
        context=[[tok.bos_id]+[tok.pad_id]*(tok.max_token_seq-1)]
        def row(event):
            result=tok.event2tokens(event)
            if not result:raise ValueError('多轨事件编码超出词表')
            return result
        def append(event):context.append(row(event))
        append(['time_signature',0,0,0,3,1])
        append(['set_tempo',0,0,0,round(p['project']['tempo'])])
        source_program=PROGRAMS[p['selected']['instrument']]
        if source_program==128:raise ValueError('请选择旋律乐器轨作为编配依据，不能选鼓轨')
        append(['patch_change',0,0,1,0,source_program])
        parts=[]
        for i,instrument in enumerate(p['instruments']):
            track=i+2;channel=9 if instrument=='drums' else i+1
            append(['patch_change',0,0,track,channel,0 if instrument=='drums' else PROGRAMS[instrument]])
            parts.append(dict(track=track,channel=channel,instrument=instrument,notes=[]))
        total_ticks=round((p['end']-p['start'])*16)
        known=[]
        for note in p['source']:
            tick=round((note['start_beat']-p['start'])*16)
            duration=min(2047,max(1,round(note['duration_beats']*16)),total_ticks-tick)
            if duration>0:known.append((tick,note['pitch'],duration,note['velocity']))
        # Silent bar boundaries schedule decoding, without injecting invented notes.
        for boundary in range(64,total_ticks,64):
            if not any(n[0]==boundary for n in known):known.append((boundary,None,0,0))
        known.sort(key=lambda n:(n[0],-1 if n[1] is None else n[1]))
        cache=DynamicCache();used=0;last_tick=0;last_quarter=0;active={};generated=0;last_hidden=None
        def available(part,tick):
            return not rich or sum(until>tick for (track,pitch),until in active.items() if track==part['track'])<POLYPHONY[part['instrument']]
        def valid_fractions(quarter,stop,at):
            return [fraction for fraction in range(max(0,max(last_tick,at)-quarter*16),min(15,stop-1-quarter*16,int(total_ticks-8 if rich else total_ticks-1)-quarter*16)+1)
                    if any(available(candidate,quarter*16+fraction) for candidate in parts)]
        def covered(part,bar):
            a=p['start']+bar*4;b=a+4
            return any(n['start_beat']<b and n['start_beat']+n['duration_beats']>a for n in part['notes'])
        def forward():
            nonlocal used,last_hidden
            if used==len(context):return last_hidden
            pending=torch.tensor([context[used:]],dtype=torch.long,device=self.device)
            hidden=model.forward(pending,cache=cache)[:,-1];used=len(context);last_hidden=hidden
            return hidden
        def choose(logits,ids):
            if not ids:raise ValueError('当前生成约束无有效候选，原曲未改')
            indexes=torch.tensor(ids,device=logits.device)
            scores=logits[0,indexes].float()
            if name=='track':
                # Prefer parts not yet active this bar; keep model choice among them.
                offsets=[]
                for token in ids:
                    candidate=next(x for x in parts if x['track']==token-tok.parameter_ids['track'][0])
                    offsets.append(1.8 if not covered(candidate,current_bar) else 0)
                scores=scores+torch.tensor(offsets,device=scores.device)
            if p['guided'] and name=='pitch' and part is not None:
                from .harmony import pitch_bias
                scores=scores+torch.tensor([pitch_bias(p['harmony'],p['start']+onset/16,part['instrument'],token-tok.parameter_ids['pitch'][0]) for token in ids],device=scores.device)
            scores=torch.softmax(scores/.9,dim=-1).cpu()
            if not torch.isfinite(scores).all():raise ValueError('多乐器模型概率出现非有限值')
            order=torch.argsort(scores,descending=True)[:min(20,len(ids))]
            probs=scores[order];mass=probs.cumsum(0)-probs
            probs[mass>.95]=0
            return ids[int(order[torch.multinomial(probs,1,generator=rng).item()])]
        def parameter(name,values):return [tok.parameter_ids[name][v] for v in values]
        with torch.inference_mode():
            index=0
            while index<len(known):
                at=known[index][0]
                while index<len(known) and known[index][0]==at:
                    tick,pitch,duration,velocity=known[index]
                    if pitch is not None:
                        append(['note',tick//16-last_quarter,tick%16,1,0,pitch,velocity,duration])
                        last_quarter=tick//16;last_tick=tick
                    index+=1
                stop=known[index][0] if index<len(known) else total_ticks
                last_tick=max(last_tick,at)
                current_bar=at//64
                closing_bar=at%64==0 or stop//64>current_bar or index==len(known)
                # Bound compute/density; no hand-written accompaniment notes.
                budget=min(24,max(len(parts) if rich else 4,math.ceil((stop-at)/16*8)))
                for event_index in range(budget):
                    if generated>=maximum_events:raise ValueError('生成音符达到上限，请缩短旋律或减少小节；没有交付截断伴奏')
                    hidden=forward();token_cache=DynamicCache();sequence=[];event=[];part=None;onset=None
                    for i,name in enumerate(['event',*tok.events['note']]):
                        x=None if not sequence else torch.tensor([[sequence[-1]]],dtype=torch.long,device=self.device)
                        logits=model.forward_token(hidden if not sequence else None,x,cache=token_cache)[:,-1]
                        if name=='event':
                            # Fulfil requested instrumentation during decoding,
                            # never by adding hand-written notes after generation.
                            missing_parts=[candidate for candidate in parts if not covered(candidate,current_bar)]
                            can_start=any(valid_fractions(last_quarter+delta,stop,at) for delta in range(max(0,at//16-last_quarter),(stop-1)//16-last_quarter+1))
                            allowed=[tok.event_ids['note']] if can_start else []
                            if not can_start or not closing_bar or not missing_parts:allowed.append(tok.eos_id)
                        elif name=='time1':allowed=parameter(name,[delta for delta in range(max(0,at//16-last_quarter),(stop-1)//16-last_quarter+1) if valid_fractions(last_quarter+delta,stop,at)])
                        elif name=='time2':
                            quarter=last_quarter+event[0]
                            allowed=parameter(name,valid_fractions(quarter,stop,at))
                        elif name=='track':
                            missing_parts=[candidate for candidate in parts if not covered(candidate,current_bar)]
                            eligible=missing_parts if closing_bar and budget-event_index<=len(missing_parts) else parts
                            eligible=[candidate for candidate in eligible if available(candidate,onset)]
                            if not eligible:eligible=[candidate for candidate in parts if available(candidate,onset)]
                            allowed=parameter(name,[candidate['track'] for candidate in eligible])
                        elif name=='channel':allowed=parameter(name,[part['channel']])
                        elif name=='pitch':
                            lo,hi=(RICH_RANGES if rich else RANGES).get(part['instrument'],(36,96))
                            candidates=[pitch for pitch in range(lo,hi+1) if active.get((part['track'],pitch),-1)<=onset]
                            allowed=parameter(name,candidates)
                        elif name=='velocity':allowed=parameter(name,range(1,128))
                        else:
                            remaining=total_ticks-onset
                            minimum={'strings':16,'pad':8 if rich else 16,'bass':4,'guitar':2,'epiano':4 if rich else 1}.get(part['instrument'],1)
                            maximum={'strings':64,'pad':128 if rich else 64,'bass':48 if rich else 32,'guitar':32,'drums':16}.get(part['instrument'],64)
                            allowed=parameter(name,range(min(minimum,remaining),min(maximum,remaining)+1))
                        token=choose(logits,allowed);sequence.append(token)
                        if name=='event':
                            if token==tok.eos_id:break
                        else:
                            value=token-tok.parameter_ids[name][0];event.append(value)
                            if name=='time2':onset=(last_quarter+event[0])*16+value
                            elif name=='track':part=next(part for part in parts if part['track']==value)
                    if sequence[0]==tok.eos_id:break
                    context.append(sequence)
                    delta,fraction,track,channel,pitch,velocity,duration=event
                    last_quarter+=delta;last_tick=onset;generated+=1
                    active[(track,pitch)]=onset+duration
                    part['notes'].append(dict(pitch=pitch,start_beat=p['start']+onset/16,duration_beats=duration/16,velocity=velocity))
        missing=[NAMES[part['instrument']]+'第'+str(bar+1)+'小节' for part in parts for bar in range(total_ticks//64) if not covered(part,bar)]
        if missing:raise ValueError('模型未生成这些声部小节的音符：'+'、'.join(missing)+'；没有用规则填充，请重试或减少乐器')
        tracks=[]
        for part in parts:
            instrument=part['instrument']
            tracks.append(dict(name=NAMES[instrument],instrument=instrument,role='bass' if instrument=='bass' else 'drums' if instrument=='drums' else 'accompaniment',
                notes=part['notes'],volume=MIX[instrument][0] if rich else .5 if instrument!='bass' else .6,pan=MIX[instrument][1] if rich else 0))
        return dict(kind='accompaniment',arrangement_mode='selected_melody_full_band' if rich else 'custom_parts',source_track_id=p['selected']['id'],start_beat=p['start'],end_beat=p['end'],tracks=tracks,
            harmony=p['harmony'],harmony_guidance=p['guided'],source_note_count=len(p['source']),context_track_ids=[p['selected']['id']],model={**self.info,'conditioning':'live selected melody and generated parts in one cache; no A-demo notes and no chord-pitch bias'} if rich else self.info,timing={'total_ms':(time.perf_counter()-started)*1000},
            music_quality_verified=False,decoding='16 subdivisions per quarter; learned note events under per-bar coverage, range, duration and optional harmony logit preferences; melody forced, no rule note filling')
