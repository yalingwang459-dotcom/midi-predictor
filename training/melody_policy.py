"""Explicit, optional melodic preferences, never a classical-composition certificate.
Hard range + soft tonal/linear scores. Raw model probabilities remain untouched.
"""
from collections import Counter


def validate_policy(value):
    if value is None:return None
    if not isinstance(value,dict):raise ValueError('旋律条件须为对象')
    enabled=value.get('enabled',False)
    if type(enabled) is not bool:raise ValueError('旋律条件开关须为布尔值')
    if not enabled:return None
    low=value.get('low',48);high=value.get('high',84);tonic=value.get('tonic');mode=value.get('mode','major')
    if type(low) is not int or type(high) is not int or not 0<=low<=high<=127:raise ValueError('音域范围无效')
    if tonic is not None and (type(tonic) is not int or not 0<=tonic<=11):raise ValueError('主音须为0–11或未指定')
    if mode not in ('major','minor'):raise ValueError('调式须为大调或小调')
    horizontal=value.get('horizontal',True);closing=value.get('closing',False)
    if type(horizontal) is not bool or type(closing) is not bool:raise ValueError('横向偏好与收束开关须为布尔值')
    if closing and tonic is None:raise ValueError('收束偏好需要先指定调性')
    return dict(low=low,high=high,tonic=tonic,mode=mode,horizontal=horizontal,closing=closing)


def horizontal_stats(pitches,events=None):
    if events is not None:
        from .note_repetition import contiguous_groups
        if [n[2] for n in events]!=list(pitches):raise ValueError('统计音高与时序不一致')
        blocks=[[n[2] for n in group] for group in contiguous_groups(events[-64:])]
        parts=[horizontal_stats(block) for block in blocks];intervals=[b-a for block in blocks for a,b in zip(block,block[1:])]
        patterns=Counter(tuple(block[i+j+1]-block[i+j] for j in range(3)) for block in blocks for i in range(max(0,len(block)-3)))
        windows=sum(max(0,len(block)-3) for block in blocks);repeated=sum(c-1 for c in patterns.values() if c>1)
        return dict(window_notes=sum(len(b) for b in blocks),transitions=len(intervals),same_pitch_rate=sum(v==0 for v in intervals)/len(intervals) if intervals else None,
                    semitone_rate=sum(abs(v)==1 for v in intervals)/len(intervals) if intervals else None,longest_same_pitch_run=max((p['longest_same_pitch_run'] for p in parts),default=0),
                    repeated_three_interval_patterns=repeated,repeated_three_interval_pattern_rate=repeated/windows if windows else None,time_contiguity_checked=True)
    pitches=pitches[-64:];intervals=[b-a for a,b in zip(pitches,pitches[1:])]
    maximum=run=1 if pitches else 0
    for a,b in zip(pitches,pitches[1:]):
        run=run+1 if a==b else 1;maximum=max(maximum,run)
    patterns=Counter(tuple(intervals[i:i+3]) for i in range(max(0,len(intervals)-2)))
    repeated=sum(c-1 for c in patterns.values() if c>1);windows=max(0,len(intervals)-2)
    return dict(window_notes=len(pitches),transitions=len(intervals),
                same_pitch_rate=sum(i==0 for i in intervals)/len(intervals) if intervals else None,
                semitone_rate=sum(abs(i)==1 for i in intervals)/len(intervals) if intervals else None,
                longest_same_pitch_run=maximum,repeated_three_interval_patterns=repeated,
                repeated_three_interval_pattern_rate=repeated/windows if windows else None)


def adjustments(pitches,policy):
    """Only observed past notes. Each delta has a visible explanation."""
    delta=[0.0]*128;allowed=[True]*128;reasons=[[] for _ in range(128)]
    if policy is None:return delta,allowed,reasons
    pitches=pitches[-64:];intervals=[b-a for a,b in zip(pitches,pitches[1:])];last=pitches[-1] if pitches else None
    tonic=policy['tonic'];scale=None
    if tonic is not None:
        scale={(tonic+i)%12 for i in ((0,2,4,5,7,9,11) if policy['mode']=='major' else (0,2,3,5,7,8,10))}
        if policy['mode']=='minor' and policy['closing']:scale.add((tonic+11)%12)
    patterns=Counter(tuple(intervals[i:i+3]) for i in range(max(0,len(intervals)-2)))
    def add(p,value,reason):delta[p]+=value;reasons[p].append(dict(reason=reason,logit_delta=value))
    for pitch in range(128):
        if not policy['low']<=pitch<=policy['high']:
            allowed[pitch]=False;reasons[pitch].append(dict(reason='超出指定音域',hard=True));continue
        if scale is not None and pitch%12 not in scale:add(pitch,-1.2,'不在指定调式音集中（软偏好，非禁用变化音）')
        if last is None:continue
        step=pitch-last
        if policy['horizontal']:
            if len(pitches)>=2 and pitches[-2]==last==pitch:add(pitch,-1.5,'第三次及以上连续同音（软降权）')
            if len(intervals)>=2 and all(abs(i)==1 for i in intervals[-2:]) and abs(step)==1:add(pitch,-1.5,'第三次及以上连续小二度（软降权）')
            if len(intervals)>=6 and abs(step)==1 and sum(abs(i)==1 for i in intervals[-12:])/len(intervals[-12:])>=.5:add(pitch,-.5,'近期小二度占比较高（软降权）')
            if len(intervals)>=3 and 0<abs(step)<=2 and all(i*step>0 and abs(i)<=2 for i in intervals[-3:]):add(pitch,-.7,'连续同方向级进较长（软降权，并非禁止音阶）')
            if intervals and abs(intervals[-1])>=5:
                if 0<abs(step)<=2 and step*intervals[-1]<0:add(pitch,.8,'跳进后反向小步回补倾向')
                elif abs(step)>=5 and step*intervals[-1]>0:add(pitch,-1.,'连续同方向较大跳进（软降权）')
            if len(intervals)>=2 and patterns.get(tuple(intervals[-2:]+[step]),0)>=2:add(pitch,-.8,'同一三音程模式此前已多次出现（轻度降权）')
        if policy['closing'] and pitch%12==tonic:
            add(pitch,1.4,'用户指定收束：偏向主音；未判断和声终止式')
            if 0<abs(step)<=2:add(pitch,.4,'小步进入主音的收束倾向')
    return delta,allowed,reasons


def apply_policy(scores,pitches,policy):
    import torch
    delta,allowed,reasons=adjustments(pitches,policy)
    adjusted=scores+torch.tensor(delta,dtype=scores.dtype,device=scores.device)
    adjusted=adjusted.masked_fill(~torch.tensor(allowed,dtype=torch.bool,device=scores.device),float('-inf'))
    if not torch.isfinite(adjusted).any():raise ValueError('指定音域内没有有效候选')
    return adjusted,reasons


def evidence(pitches,policy,reasons,chosen,raw_best=None,events=None):
    return dict(enabled=policy is not None,settings=policy,stats=horizontal_stats(pitches,events),
                chosen_reasons=reasons[chosen] if reasons else [],selected_pitch=chosen,
                original_best_pitch=raw_best,original_best_reasons=reasons[raw_best] if reasons and raw_best is not None else [],
                changed_from_raw=raw_best is not None and raw_best!=chosen,
                scope='Hard register and optional heuristic preferences, not learned rules or a verdict on classical correctness. No harmony supplied/checked.')
