"""Raw research rollout, with unsupported states exposed and no note repair."""
import copy,math
from fractions import Fraction as Q
import torch
from .attack_candidate_batch import ROLES
from .attack_onset_delta import decode_onset_candidate
from .observed_meter import vector

def inference_batch(tokens,clocks):
    if not tokens or len(tokens)!=len(clocks):raise ValueError('Invalid visible context')
    tokens=tokens[-64:];clocks=clocks[-64:]
    if tokens[-1]['role'] not in ('note_attack','grace_attack'):raise ValueError('Visible input must end at attack')
    pitches=[];roles=[];durations=[]
    for t in tokens:
        role=ROLES[t['role']];p=t['pitch'];d=Q(t['written_duration_quarters'])
        if d<=0 or (role<=2 and (type(p) is not int or not 0<=p<=127)) or (role>2 and p is not None):raise ValueError('Invalid visible token')
        pitches.append(128 if p is None else p);roles.append(role);durations.append(math.log2(float(d)))
    return dict(schema='research_written_attack_v1',pitch=torch.tensor([pitches]),role=torch.tensor([roles]),log_written_duration=torch.tensor([durations]),lengths=torch.tensor([len(tokens)]),observed_clock=torch.tensor([clocks],dtype=torch.float))

def rollout(model,tokens,clocks,current,meter,durations,waits,deltas,steps=96):
    if not 1<=steps<=96:raise ValueError('Research horizon must be1..96')
    context=copy.deepcopy(tokens);clock=copy.deepcopy(clocks);state=copy.deepcopy(current);events=[];diagnostics=[]
    bar=Q(meter[0]*4,meter[1]);phase=Q(current['bar_position_quarters'])%bar
    previous_onset=Q(current['onset_quarters']);model.eval()
    with torch.no_grad():
        for index in range(steps):
            heads=model(inference_batch(context,clock))
            if len(heads)!=5 or any(not torch.isfinite(h).all() for h in heads):return dict(events=events,diagnostics=diagnostics,stop='invalid_logits')
            classes=[int(h[0].argmax()) for h in heads]
            record=dict(step=index,raw_classes=classes)
            try:candidate=decode_onset_candidate(classes,state,durations,waits,deltas)
            except ValueError as error:
                record['error']=str(error);diagnostics.append(record);return dict(events=events,diagnostics=diagnostics,stop='invalid_raw_output')
            record['candidate']=candidate;diagnostics.append(record)
            if candidate['onset_quarters'] is None:return dict(events=events,diagnostics=diagnostics,stop=candidate['timing_status'])
            onset=Q(candidate['onset_quarters']);delta=onset-previous_onset
            phase=(phase+delta)%bar
            # Keep all raw candidates, including overlaps/head disagreements.
            # A generated total duration is not claimed to reproduce source tie heads.
            if state['pending_tie']:
                record['silence_consistency']='unknown_current_tie_end'
            else:
                gap=delta-Q(state['written_duration_quarters']);record['actual_notated_gap']=str(gap)
                record['overlap']=gap<0;record['silence_head_disagrees']=gap!=Q(waits[classes[3]])
                if gap>0:
                    rest=dict(role='written_rest',pitch=None,written_duration_quarters=str(gap));context.append(rest)
                    rest_phase=(phase-delta+Q(state['written_duration_quarters']))%bar;clock.append(vector(meter,rest_phase))
            token=dict(role='note_attack',pitch=candidate['pitch'],written_duration_quarters=candidate['notated_duration_quarters'])
            context.append(token);clock.append(vector(meter,phase));events.append(dict(candidate,origin='generated_flat_attack',duration_semantics='predicted_total_notated_duration_not_source_tie_segmentation',bar_position_quarters=str(phase)))
            state=dict(pitch=candidate['pitch'],is_grace=False,pending_tie=False,onset_quarters=str(onset),written_duration_quarters=candidate['notated_duration_quarters'],bar_position_quarters=str(phase));previous_onset=onset
    return dict(events=events,diagnostics=diagnostics,stop='horizon_completed')
