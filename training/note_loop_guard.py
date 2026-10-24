"""Visible, opt-out decoding safeguard; never a learned musicality claim."""
MAX_SAME_PITCH=4


def apply_loop_guard(scores,pitches,enabled=True):
    import torch
    if type(enabled) is not bool:raise ValueError('连续同音保护须为布尔值')
    if scores.ndim!=1 or len(scores)!=128:raise ValueError('Expected128absolute MIDI scores')
    run=0;last=pitches[-1] if pitches else None
    for pitch in reversed(pitches):
        if pitch!=last:break
        run+=1
    adjusted=scores.clone();triggered=enabled and run>=MAX_SAME_PITCH
    if triggered:
        adjusted[last]=float('-inf')
        if not torch.isfinite(adjusted).any():raise ValueError('连续同音保护已触发，但当前音域没有其他合法音高；请扩大音域或关闭保护')
    return adjusted,dict(enabled=enabled,triggered=triggered,run_length=run,max_same_pitch=MAX_SAME_PITCH,
                         excluded_pitch=last if triggered else None,rule='decoder safeguard,not learned composition',
                         changed_selection=triggered and int(scores.argmax())==last)
