"""Fully self-fed observed event states, bounded causal window, no source future notes."""
import torch
from .generated_teacher_context import observed_only
from .tokenizer import decode_event,encode_events,tid
from .temporal_note_model import features


def bounded_context(notes,timing):
    if not notes or len(notes)!=len(timing):raise ValueError('Misaligned rollout context')
    cutoff=notes[-1][0]+notes[-1][3]-26*24
    keep=[i for i,n in enumerate(notes) if n[0]>=cutoff][-64:]
    if not keep:keep=[len(notes)-1]
    origin=notes[keep[0]][0]
    selected=[(notes[i][0]-origin,*notes[i][1:]) for i in keep]
    ts=[list(timing[i]) for i in keep]
    tokens=[tid('BOS'),tid('CONDITION')]+encode_events(selected)+[tid('TARGET')]
    return dict(tokens=tokens,target_start=len(tokens),context_notes=len(selected),observed_timing=ts),selected,ts


def rollout_states(model,row,horizons=(8,16,24)):
    if not horizons or min(horizons)<1 or max(horizons)>64:raise ValueError('Invalid rollout horizons')
    clean=observed_only(row);end=clean['target_start']-1
    notes=[decode_event(clean['tokens'][i:i+5]) for i in range(end-clean['context_notes']*5,end,5)];timing=clean['observed_timing'];states=[]
    was_training=model.training
    try:
        model.eval()
        for step in range(1,max(horizons)+1):
            _,context,ts=bounded_context(notes,timing)
            with torch.no_grad():z=model(torch.tensor([features(context,ts,64)]))
            pitch=context[-1][2]+int(z[0].argmax())-127
            if not 0<=pitch<=127:raise ValueError('Invalid generated MIDI pitch')
            gap=int(z[1][0,:49].argmax());duration=1+int(z[2][0,1:97].argmax());velocity=min(127,int(z[3].argmax())*8+4)
            onset=notes[-1][0]+notes[-1][3]+gap;meter_id,phase=timing[-1];n=(meter_id-1)//4+1;d=(2,4,8,16)[(meter_id-1)%4]
            timing.append([meter_id,(phase+notes[-1][3]+gap)%(n*96//d)]);notes.append((onset,0,pitch,duration,velocity))
            if step in horizons:
                state,_,_=bounded_context(notes,timing);run=0
                for event in reversed(notes):
                    if event[2]!=pitch:break
                    run+=1
                states.append(dict(step=step,row=state,last_pitch=pitch,same_pitch_run=run))
    finally:model.train(was_training)
    return states
