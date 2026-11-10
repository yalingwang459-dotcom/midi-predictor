"""Research-only source-grounded END decision. No repetition rule."""
from fractions import Fraction
import torch
from torch import nn
from .register_written_attack import RegisterWrittenModel
from .adjacent_written_attack import adjacent_features
from .observed_meter import advance,vector,timing_trace
from .relative_written_attack import masked_heads
from .grace_notation import encode_written_events


def terminal_example(events,work,line):
    tokens,trace=encode_written_events(events,include_silence=True)
    if not any(t['pitch'] is not None for t in tokens):raise ValueError('No source attack')
    end=max(Fraction(e['onset_quarters'])+(Fraction(0) if e['is_grace'] else Fraction(e['duration_quarters'])) for e in trace)
    bars=[e for e in events if e['kind']=='bar']
    if not bars or bars[-1]['mark']!='|.' or Fraction(bars[-1]['onset_quarters'])!=end:raise ValueError('No exact explicit final bar at whole-line endpoint')
    at=max(i for i,t in enumerate(tokens) if t['pitch'] is not None)
    if tokens[at]['role']!='note':raise ValueError('Grace-only ending not admitted')
    tv,sv,_=timing_trace(tokens,trace);start=max(0,at-63);context=tokens[start:at+1]
    row=dict(canonical_work=work,source_line=line,observed=context,source_previous_event_index=at)
    view=[a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(context),tv[start:at+1],context)]
    return dict(row=row,view=view,timing=tv[start:at+1],state=sv[at],terminal_silence=tokens[at+1:],final_bar_onset=str(end))

class LearnedEndModel(RegisterWrittenModel):
    def __init__(self,durations,waits):
        super().__init__(durations,waits);self.end=nn.Linear(48,2)
        with torch.no_grad():self.end.weight.zero_();self.end.bias.copy_(torch.tensor([4.,-4.]))
    def forward(self,x,lengths):
        embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3],x[:,:,3:8],x[:,:,8:9]],-1)
        packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.rnn(packed);self.last_end=self.end(h[-1])
        return [head(h[-1]) for head in self.heads]
    def core_state(self):return {k:v for k,v in self.state_dict().items() if not k.startswith('end.')}

def view_batch(views):
    lengths=torch.tensor([len(v) for v in views]);x=torch.zeros(len(views),int(max(lengths)),9);x[:,:,1]=5
    for j,v in enumerate(views):x[j,:len(v)]=torch.tensor(v)
    return x,lengths

def end_metrics(model,views):
    predictions=[];probabilities=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(views),128):
            x,n=view_batch(views[start:start+128]);model(x,n);probabilities.extend(model.last_end.softmax(-1)[:,1].tolist());predictions.extend(model.last_end.argmax(-1).tolist())
    return dict(n=len(views),predicted_end=sum(predictions),end_fraction=sum(predictions)/len(views) if views else None,mean_end_probability=sum(probabilities)/len(views) if views else None,probabilities=probabilities)

def rollout(model,row,timing,state,durations,waits,use_end,attacks=96):
    context=list(row['observed']);timing=list(timing);meter=state['meter'];phase=state['phase_quarters'];events=[];probabilities=[];stopped=None;model.eval()
    with torch.no_grad():
        for _ in range(attacks):
            features=[a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(context),timing,context)]
            x=torch.tensor([features]);heads=masked_heads(model,x,torch.tensor([len(context)]),torch.tensor([context[-1]['pitch']]),'relative');probabilities.append(float(model.last_end.softmax(-1)[0,1]))
            if use_end and int(model.last_end.argmax(-1)[0])==1:stopped='learned_end';break
            p,role,duration,wait=[int(h.argmax()) for h in heads]
            if duration==0 or wait==0:stopped='unknown_timing_class';break
            phase=advance(meter,phase,context[-1]);token=dict(role='grace' if role else 'note',pitch=context[-1]['pitch']+p-127,written_duration_quarters=durations[duration]);assert 0<=token['pitch']<=127
            if waits[wait]!='0':
                rest=dict(role='rest',pitch=None,written_duration_quarters=waits[wait]);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
            context.append(token);timing.append(vector(meter,phase));context,timing=context[-64:],timing[-64:];events.append(dict(**token,wait_quarters=waits[wait]))
    return dict(events=events,stopped=stopped,end_probabilities=probabilities)
