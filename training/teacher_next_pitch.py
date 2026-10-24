"""Offline verified SkyTNT one-event pitch teacher; no actual next onset or pitch input."""
import math,time
import torch
from transformers import DynamicCache
from .tokenizer import decode_event


def context_events(row):
    end=row['target_start']-1
    notes=[decode_event(row['tokens'][i:i+5]) for i in range(end-row['context_notes']*5,end,5)]
    if len(notes)!=len(row['observed_timing']):raise ValueError('Unaligned observed meter')
    meter_id=row['observed_timing'][0][0]
    if any(t[0]!=meter_id for t in row['observed_timing']):raise ValueError('Meter change inside context')
    numerator=(meter_id-1)//4+1;denominator=(2,4,8,16)[(meter_id-1)%4]
    offset=row['observed_timing'][0][1]
    events=[['time_signature',0,0,0,numerator-1,int(math.log2(denominator))-1],
            ['set_tempo',0,0,0,120],['patch_change',0,0,1,0,0]]
    quarter=0;last_end=0
    for onset,_,pitch,duration,velocity in notes:
        tick=round((onset+offset)*16/24);length=max(1,round(duration*16/24))
        if tick<last_end:raise ValueError('Teacher16tick quantization overlaps observed notes')
        delta=tick//16-quarter
        if not 0<=delta<=127:raise ValueError('Observed rest not representable')
        events.append(['note',delta,tick%16,1,0,pitch,max(1,velocity),min(2047,length)])
        quarter=tick//16;last_end=tick+length
    return events,quarter,last_end


def predict_pitch(engine,rows):
    prepared=[context_events(r) for r in rows]
    if len({len(e) for e,_,_ in prepared})!=1:raise ValueError('Group exact context lengths; no unmasked padding')
    tok=engine.tokenizer;contexts=[]
    for events,_,_ in prepared:
        encoded=[[tok.bos_id]+[tok.pad_id]*(tok.max_token_seq-1)]
        for event in events:
            tokens=tok.event2tokens(event)
            if not tokens:raise ValueError('Unrepresentable teacher event')
            encoded.append(tokens)
        contexts.append(encoded)
    started=time.perf_counter()
    with torch.inference_mode():
        hidden=engine.model(torch.tensor(contexts,dtype=torch.long,device=engine.device))[:,-1]
        cache=DynamicCache();sequence=[];attributes=[{} for _ in rows]
        for name in ('event','time1','time2','track','channel','pitch'):
            inp=None if not sequence else torch.tensor([[s] for s in sequence[-1]],dtype=torch.long,device=engine.device)
            logits=engine.model.forward_token(hidden if not sequence else None,inp,cache=cache)[:,-1]
            if name=='pitch':
                selected=logits[:,tok.parameter_ids['pitch']].float().cpu()
                return selected,(time.perf_counter()-started)*1000/len(rows)
            choices=[]
            for i,(_,quarter,start) in enumerate(prepared):
                if name=='event':allowed=[tok.event_ids['note']]
                else:
                    if name=='time1':values=range(start//16-quarter,min(127,(start+32)//16-quarter)+1)
                    elif name=='time2':
                        q=quarter+attributes[i]['time1'];values=range(max(0,start-q*16),min(15,start+32-q*16)+1)
                    elif name=='track':values=[1]
                    else:values=[0]
                    allowed=[tok.parameter_ids[name][v] for v in values]
                if not allowed:raise ValueError('No valid teacher onset')
                token=allowed[int(logits[i,allowed].argmax())];choices.append(token)
                if name!='event':attributes[i][name]=token-tok.parameter_ids[name][0]
            sequence.append(choices)
    raise RuntimeError('No pitch step')
