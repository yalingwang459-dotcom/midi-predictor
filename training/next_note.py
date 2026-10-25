"""One-event decoding: never generates a phrase and truncates it.
Experimental existing-weight baseline; no 500 ms or minimum-Mac certification.
"""
import time

def prepare(value):
    from .desktop_service import validate_project_request, PROGRAMS
    project, track = validate_project_request(value)
    if (project['numerator'],project['denominator']) != (4,4):
        raise ValueError('单音符实验版暂支持4/4拍')
    if track['instrument'] == 'drums':
        raise ValueError('单音符补全暂不支持鼓轨')
    notes = sorted(track['notes'], key=lambda n: (n['start_beat'], n['pitch']))
    end = max(n['start_beat'] + n['duration_beats'] for n in notes)
    # Last 64 events bound prefill cost. Preserve absolute timing via an origin.
    notes = notes[-64:]
    origin = int(notes[0]['start_beat'])
    events = [['time_signature',0,0,0,3,1],
              ['set_tempo',0,0,0,round(project['tempo'])],
              ['patch_change',0,0,1,0,PROGRAMS[track['instrument']]]]
    quarter = 0
    for n in notes:
        tick = round((n['start_beat']-origin)*16)
        if tick//16-quarter > 127:
            raise ValueError('上下文休止过长，请缩短音符间隔')
        events.append(['note',tick//16-quarter,tick%16,1,0,n['pitch'],n['velocity'],min(2047,max(1,round(n['duration_beats']*16)))])
        quarter=tick//16
    start=max(round((end-origin)*16),quarter*16)
    limit=round((64*project['numerator']*4/project['denominator']-origin)*16)
    if start>=limit:raise ValueError('已到工程末尾')
    return project, track, events, origin, quarter, start, limit

def repetition_adjustment(pitches, enabled,notes=None,next_start=None):
    if type(enabled) is not bool:raise ValueError('减少连续同音须为布尔值')
    if not pitches:return None,0,0.0
    from .note_repetition import checked_run
    last=pitches[-1];run=checked_run(pitches,notes,next_start)
    return last,run,3.0 if enabled and run>=2 else 0.0


def generate(engine, value):
    import torch
    from transformers import DynamicCache
    started=time.perf_counter()
    project,track,events,origin,quarter,start,limit=prepare(value)
    from .note_repetition import project_note_events,connected_pitches,touching
    policy_events=project_note_events(track["notes"])
    last_pitch,repeat_count,penalty=repetition_adjustment([e[2] for e in policy_events],value.get("reduce_repetition",False),notes=policy_events)
    from .note_loop_guard import apply_loop_guard
    from .melody_policy import validate_policy,apply_policy,evidence
    policy=validate_policy(value.get("melody_policy"))
    policy_pitches=[e[5] for e in events[3:]]
    reasons=None
    tok=engine.tokenizer
    context=[[tok.bos_id]+[tok.pad_id]*(tok.max_token_seq-1)]
    for event in events:
        tokens=tok.event2tokens(event)
        if not tokens:raise ValueError('音符上下文无法编码')
        context.append(tokens)
    with torch.inference_mode():
        hidden=engine.model.forward(torch.tensor([context],dtype=torch.long,device=engine.device),cache=DynamicCache())[:,-1]
        cache=DynamicCache(); sequence=[]; attributes={}; pitch_candidates=[]; ranked_candidates=[]
        for name in ['event',*tok.events['note']]:
            x=None if not sequence else torch.tensor([[sequence[-1]]],dtype=torch.long,device=engine.device)
            logits=engine.model.forward_token(hidden if not sequence else None,x,cache=cache)[:,-1]
            if name=='event': allowed=[tok.event_ids['note']]
            else:
                if name=='time1': values=range(start//16-quarter,min(127,(min(start+32,limit-1))//16-quarter)+1)
                elif name=='time2':
                    q=quarter+attributes['time1']
                    values=range(max(0,start-q*16),min(15,start+32-q*16,limit-1-q*16)+1)
                elif name=='track':values=[1]
                elif name=='channel':values=[0]
                elif name=='pitch':values=range(128)
                elif name=='velocity':values=range(1,128)
                else:
                    onset=(quarter+attributes['time1'])*16+attributes['time2']
                    values=range(1,min(64,limit-onset)+1)
                allowed=[tok.parameter_ids[name][v] for v in values]
            if not allowed:raise ValueError('下一个音符无有效候选')
            # Greedy baseline: stable suggestions, no random fallback or rule pitches.
            scores=logits[0,allowed].float()
            if name=='pitch':
                # Conditional pitch distribution at this exact decode step;
                # not a calibrated quality/confidence score for a full note.
                probabilities=torch.softmax(scores,dim=-1)
                top=torch.topk(probabilities,5)
                pitch_candidates=[dict(pitch=allowed[index]-tok.parameter_ids['pitch'][0],probability=prob)
                                  for index,prob in zip(top.indices.cpu().tolist(),top.values.cpu().tolist())]
                next_start=(origin+quarter+attributes['time1']+attributes['time2']/16)*24
                last_pitch,repeat_count,penalty=repetition_adjustment(policy_pitches,value.get('reduce_repetition',False),notes=policy_events,next_start=next_start)
                connected=connected_pitches(policy_events) if touching(policy_events[-1],(next_start,0,last_pitch,1,1)) else []
                scores,reasons=apply_policy(scores,connected,policy)
                if penalty:scores[last_pitch]-=penalty
                scores,loop_guard=apply_loop_guard(scores,policy_pitches,value.get('loop_guard',True),notes=policy_events,next_start=next_start)
                adjusted=torch.softmax(scores,dim=-1)
                top=torch.topk(adjusted,min(5,int(torch.isfinite(adjusted).sum().item())))
                ranked_candidates=[dict(pitch=allowed[index]-tok.parameter_ids['pitch'][0],weight=weight,
                                        raw_probability=float(probabilities[index].item()))
                                   for index,weight in zip(top.indices.cpu().tolist(),top.values.cpu().tolist())]
            token=allowed[int(scores.argmax().item())]
            sequence.append(token)
            if name!='event':attributes[name]=token-tok.parameter_ids[name][0]
    note=dict(pitch=attributes['pitch'],start_beat=origin+((quarter+attributes['time1'])*16+attributes['time2'])/16,
              duration_beats=attributes['duration']/16,velocity=attributes['velocity'])
    return dict(kind='next_note',track_id=track['id'],notes=[note],model={**engine.info,'capabilities':['next_note'],'conditioning':'last 64 events of selected track; one-event greedy decoding'},
                explanation=dict(context_pitches=[e[5] for e in events[3:]],pitch_candidates=pitch_candidates,
                    melody_policy=evidence(policy_pitches,policy,reasons,attributes["pitch"],pitch_candidates[0]["pitch"],events=policy_events),
                    pitch_conditioning='given context and already chosen next onset, track and channel',
                    selection='highest legal model score with visible preferences and opt-out loop guard',loop_guard=loop_guard,ranked_candidates=ranked_candidates,
                    repetition=dict(enabled=value.get('reduce_repetition',False),run_length=repeat_count,penalty_logits=penalty),constraints=dict(max_rest_beats=2,max_duration_beats=4,allow_repeated_pitch=True,max_consecutive_same_pitch=4 if loop_guard['enabled'] else None)),
                context_notes=len(events)-3,request_ms=(time.perf_counter()-started)*1000,
                performance_certified=False,decoding='one note event; greedy constrained token decoding')
