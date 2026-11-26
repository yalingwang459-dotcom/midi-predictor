"""Research-only causal variable-length encoder; no target events in context."""
import torch
from torch.nn.utils.rnn import pack_padded_sequence

def observed_events(row,requested_length):
    boundary=row['target_event_index'];assert boundary%2==0
    count=min(requested_length,boundary//2)
    events=[dict(e) for e in row['events'][boundary-2*count:boundary]]
    assert events and events[0]['vel']>0 and events[-1]['vel']==0
    events[0]['time']=0.
    return events

def features(model,event_lists):
    histories=[[dict(inst=model.instrument_start_token,pitch=model.pitch_start_token,time=0.,vel=0)]+events for events in event_lists]
    batch=len(histories);width=max(map(len,histories));inst=torch.zeros(batch,width,dtype=torch.long);pitch=inst.clone();times=torch.zeros(batch,width);velocity=times.clone()
    for i,events in enumerate(histories):
        for j,event in enumerate(events):inst[i,j]=event['inst'];pitch[i,j]=event['pitch'];times[i,j]=event['time'];velocity[i,j]=event['vel']
    x=model.instrument_emb(inst)+model.pitch_emb(pitch)+model.time_emb(times)+model.vel_emb(velocity)
    packed=pack_padded_sequence(x,torch.tensor([len(h) for h in histories]),batch_first=True,enforce_sorted=False)
    initial=tuple(s.expand(model.rnn.num_layers,batch,-1).contiguous() for s in model.initial_state)
    _,state=model.rnn(packed,initial)
    last=state[0][-1].unsqueeze(1)
    return (model.h_proj(last)+model.instrument_emb(torch.ones(batch,1,dtype=torch.long))).tanh()[:,0,:]

def pitch_logits(model,event_lists):
    return model.projection('p')(features(model,event_lists))

def teacher_components(model,event_lists,on_events,off_events):
    """Causal pitch plus teacher-forced velocity/onset/duration likelihoods.

    Gold NoteOn is appended only to obtain the state needed for NoteOff timing.
    Pitch reads the preceding recurrent state; unidirectionality prevents lookahead.
    """
    from torch.nn.utils.rnn import pad_packed_sequence
    histories=[[dict(inst=model.instrument_start_token,pitch=model.pitch_start_token,time=0.,vel=0)]+events+[dict(on)] for events,on in zip(event_lists,on_events)]
    batch=len(histories);width=max(map(len,histories));inst=torch.zeros(batch,width,dtype=torch.long);pitch=inst.clone();times=torch.zeros(batch,width);velocity=times.clone()
    for i,events in enumerate(histories):
        for j,event in enumerate(events):inst[i,j]=event['inst'];pitch[i,j]=event['pitch'];times[i,j]=event['time'];velocity[i,j]=event['vel']
    x=model.instrument_emb(inst)+model.pitch_emb(pitch)+model.time_emb(times)+model.vel_emb(velocity)
    packed=pack_padded_sequence(x,torch.tensor([len(h) for h in histories]),batch_first=True,enforce_sorted=False)
    initial=tuple(s.expand(model.rnn.num_layers,batch,-1).contiguous() for s in model.initial_state)
    output,_=model.rnn(packed,initial);padded,_=pad_packed_sequence(output,batch_first=True);indices=torch.arange(batch);last=torch.tensor([len(h)-1 for h in histories]);before=padded[indices,last-1].unsqueeze(1);after=padded[indices,last].unsqueeze(1)
    instrument=model.instrument_emb(torch.ones(batch,1,dtype=torch.long));base=model.h_proj(before)+instrument
    logits=model.projection('p')(base.tanh())[:,0,:]
    target_pitch=torch.tensor([[e['pitch']] for e in on_events]);target_vel=torch.tensor([[float(e['vel'])] for e in on_events]);target_time=torch.tensor([[float(e['time'])] for e in on_events]);duration=torch.tensor([[float(e['time'])] for e in off_events])
    after_pitch=base+model.pitch_emb(target_pitch)
    velocity_nll=-model.vel_dist(model.projection('v')(after_pitch.tanh()),target_vel)['log_prob'][:,0]
    after_velocity=after_pitch+model.vel_emb(target_vel)
    onset_nll=-model.time_dist(model.projection('t')(after_velocity.tanh()),target_time)['log_prob'][:,0]
    offset_context=model.h_proj(after)+instrument+model.pitch_emb(target_pitch)+model.vel_emb(torch.zeros(batch,1))
    duration_nll=-model.time_dist(model.projection('t')(offset_context.tanh()),duration)['log_prob'][:,0]
    return dict(logits=logits,velocity_nll=velocity_nll,onset_nll=onset_nll,duration_nll=duration_nll)
