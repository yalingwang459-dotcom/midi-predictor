"""Offline experiment: continue a self-authored multi-track four-bar prompt.
No reference-song notes/audio, chord logit bias, automatic training or template
note filling in the generated region. The first four bars are explicitly human
arranged; following events come from the verified pretrained MIDI model.
Not yet a native-application feature or a validated R&B style model.
"""
import copy
import time


def make_prompt():
    instruments=[('keys','电钢琴','epiano','accompaniment',.64,-.14),
                 ('bass','低音','bass','bass',.65,0),
                 ('drums','鼓','drums','drums',.52,0),
                 ('guitar','吉他','guitar','counter',.36,.24),
                 ('pad','铺底','pad','accompaniment',.24,-.28)]
    tracks=[dict(id=i,name=n,instrument=s,role=r,volume=v,pan=p,mute=False,solo=False,notes=[]) for i,n,s,r,v,p in instruments]
    def add(track,pitch,start,duration,velocity):
        tracks[track]['notes'].append(dict(pitch=pitch,start_beat=start,duration_beats=min(duration,16-start),velocity=velocity))
    voicings=[[57,61,62,66],[55,59,62,66],[55,61,64,66],[54,57,61,64]]
    roots=[35,40,33,38]
    for bar,(voicing,root) in enumerate(zip(voicings,roots)):
        base=bar*4
        for at,length,vel in [(0,1.35,67),(1.75,.6,54),(3,.65,60)]:
            for i,pitch in enumerate(voicing):add(0,pitch,base+at,length,vel+[0,-6,-3,3][i])
        for at,length,pitch,velocity in [(0,1.35,root,82),(1.5,.35,root+12,63),(2.5,.8,root+7,70),(3.5,.35,root+12,60)]:
            add(1,pitch,base+at,length,velocity)
        for at,vel in [(0,88),(1.75,66),(2.5,80)]:add(2,36,base+at,.16,vel)
        for at in [1,3]:add(2,38,base+at,.17,78)
        for i,at in enumerate([0,.5,1,1.5,2,2.5,3,3.5]):add(2,42,base+at,.10,[46,34,51,32,44,35,49,31][i])
        for pitch in voicing[-2:]:add(3,pitch+12,base+2.75,.22,48)
        if bar in (1,3):
            for pitch in [voicing[1]+12,voicing[-1]+12]:add(4,pitch,base+.5,2.9,42)
    for track in tracks:track['notes'].sort(key=lambda n:(n['start_beat'],n['pitch']))
    return dict(version=1,title='原创多声部引导句',chords='Bm9 | Em9 | A13 | Dmaj9',tempo=68,numerator=4,denominator=4,bars=4,tonic=2,minor=False,
                harmony_start_bar=1,harmony_bars=4,harmony_guidance=False,tracks=tracks)


def continue_ensemble(engine,prompt,bars=16,seed=47,max_events=1200):
    import torch
    from transformers import DynamicCache
    from .desktop_service import PROGRAMS,validate_project_request
    validate_project_request(dict(project=prompt,selected_track_id=prompt['tracks'][0]['id']))
    if type(bars) is not int or not 5<=bars<=16:raise ValueError('试听实验总长须为5至16小节')
    if prompt['tempo']!=68 or prompt['numerator']!=4 or prompt['denominator']!=4:raise ValueError('本实验固定68BPM、4/4拍')
    if len(prompt['tracks'])!=5:raise ValueError('本实验使用五轨完整上下文')
    if not all(n['start_beat']+n['duration_beats']<=16 for t in prompt['tracks'] for n in t['notes']):raise ValueError('引导句限前四小节')
    started=time.perf_counter();tok=engine.tokenizer;model=engine.model;device=engine.device
    rng=torch.Generator(device='cpu').manual_seed(seed)
    context=[[tok.bos_id]+[tok.pad_id]*(tok.max_token_seq-1)]
    def append(event):
        row=tok.event2tokens(event)
        if not row:raise ValueError('多轨引导事件无法编码')
        context.append(row)
    append(['time_signature',0,0,0,3,1]);append(['set_tempo',0,0,0,68])
    parts=[]
    for i,track in enumerate(prompt['tracks']):
        channel=9 if track['instrument']=='drums' else i
        append(['patch_change',0,0,i+1,channel,0 if channel==9 else PROGRAMS[track['instrument']]])
        parts.append(dict(track=i+1,channel=channel,instrument=track['instrument']))
    known=[]
    for i,track in enumerate(prompt['tracks']):
        for n in track['notes']:known.append((round(n['start_beat']*16),i,round(n['duration_beats']*16),n))
    known.sort(key=lambda e:(e[0],e[1],e[3]['pitch']))
    quarter=0;last=0
    for tick,i,duration,n in known:
        append(['note',tick//16-quarter,tick%16,i+1,parts[i]['channel'],n['pitch'],n['velocity'],max(1,duration)])
        quarter=tick//16;last=tick
    result=copy.deepcopy(prompt);result['bars']=bars;result['chords']=''
    result['title']=f'原创R&B方向试听：4小节自写引导 + {bars-4}小节模型续写'
    event_cache=DynamicCache();used=0;active={};generated=0;end=bars*64
    generated_counts={p['instrument']:0 for p in parts}
    ranges={'epiano':(48,88),'bass':(28,55),'drums':(35,81),'guitar':(48,88),'pad':(55,88)}
    polyphony={'epiano':5,'bass':1,'drums':5,'guitar':3,'pad':3}
    def available(part,tick):
        return sum(until>tick for (track,pitch),until in active.items() if track==part['track'])<polyphony[part['instrument']]
    def fractions(q):
        return [f for f in range(max(0,max(last,256)-q*16),min(15,end-8-q*16)+1)
                if any(available(part,q*16+f) for part in parts)]
    def ids(name,values):return [tok.parameter_ids[name][v] for v in values]
    def choose(logits,allowed):
        if not allowed:raise ValueError(f'续写约束没有可用候选：{name}, beat={last/16}, event={event}, count={generated}; 没有补写规则音符')
        positions=torch.tensor(allowed,device=device)
        probabilities=torch.softmax(logits[0,positions].float()/.85,dim=-1).cpu()
        if not torch.isfinite(probabilities).all():raise ValueError('模型输出非有限值')
        order=torch.argsort(probabilities,descending=True)[:min(16,len(allowed))]
        mass=probabilities[order];mass[mass.cumsum(0)-mass>.93]=0
        return allowed[int(order[torch.multinomial(mass,1,generator=rng).item()])]
    with torch.inference_mode():
        for _ in range(max_events):
            pending=torch.tensor([context[used:]],dtype=torch.long,device=device)
            hidden=model.forward(pending,cache=event_cache)[:,-1];used=len(context)
            cache=DynamicCache();sequence=[];event=[];part=None;onset=None
            for name in ['event',*tok.events['note']]:
                previous=None if not sequence else torch.tensor([[sequence[-1]]],dtype=torch.long,device=device)
                logits=model.forward_token(hidden if not sequence else None,previous,cache=cache)[:,-1]
                if name=='event':
                    can_start=any(fractions(quarter+delta) for delta in range(max(0,16-quarter),min(4,(end-1)//16-quarter)+1))
                    allowed=[tok.event_ids['note']] if can_start else []
                    if last>=end-64:allowed.append(tok.eos_id)
                elif name=='time1':allowed=ids(name,[delta for delta in range(max(0,16-quarter),min(4,(end-1)//16-quarter)+1) if fractions(quarter+delta)])
                elif name=='time2':
                    q=quarter+event[0]
                    allowed=ids(name,fractions(q))
                elif name=='track':allowed=ids(name,[p['track'] for p in parts if available(p,onset)])
                elif name=='channel':allowed=ids(name,[part['channel']])
                elif name=='pitch':
                    lo,hi=ranges[part['instrument']]
                    allowed=ids(name,[pitch for pitch in range(lo,hi+1) if active.get((part['track'],pitch),-1)<=onset])
                elif name=='velocity':allowed=ids(name,range(1,128))
                else:
                    remaining=end-onset
                    minimum={'pad':8,'bass':4,'guitar':2,'epiano':4}.get(part['instrument'],1)
                    maximum={'pad':128,'bass':48,'guitar':32,'drums':16}.get(part['instrument'],64)
                    allowed=ids(name,range(min(minimum,remaining),min(maximum,remaining)+1))
                token=choose(logits,allowed);sequence.append(token)
                if name=='event':
                    if token==tok.eos_id:break
                else:
                    value=token-tok.parameter_ids[name][0];event.append(value)
                    if name=='time2':onset=(quarter+event[0])*16+value
                    elif name=='track':part=parts[value-1]
            if sequence[0]==tok.eos_id:break
            context.append(sequence)
            delta,fraction,track,channel,pitch,velocity,duration=event
            quarter+=delta;last=onset;active[(track,pitch)]=onset+duration;generated+=1
            generated_counts[part['instrument']]+=1
            result['tracks'][track-1]['notes'].append(dict(pitch=pitch,start_beat=onset/16,duration_beats=duration/16,velocity=velocity))
        else:raise ValueError('长段生成达到事件上限，未交付截断结果')
    if any(not count for count in generated_counts.values()):raise ValueError('模型续写遗漏声部：'+str(generated_counts))
    for original,continued in zip(prompt['tracks'],result['tracks']):
        if continued['notes'][:len(original['notes'])]!=original['notes']:raise ValueError('续写修改了原引导句')
    return result,dict(model={**engine.info,'conditioning':'all five authored prompt tracks in one continuous cache; no heuristic chord bias','capabilities':['offline_ensemble_continuation_experiment']},prompt_bars=4,generated_region=[16,bars*4],seed=seed,generated_notes=generated_counts,
        total_generated_notes=generated,total_ms=(time.perf_counter()-started)*1000,harmony_guidance=False,
        reference_audio_used_as_model_input=False,new_training=False,music_quality_verified=False,
        termination='EOS or exhausted legal onsets; last half beat reserved for release; no synthetic closing chord',
        method='all five prompt parts condition one continuous KV cache; learned continuation after four authored bars; no pitch-class harmony bias')
