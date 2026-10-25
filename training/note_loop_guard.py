"""Visible, opt-out decoding safeguard; never a learned musicality claim."""
MAX_SAME_PITCH=4


def apply_loop_guard(scores,pitches,enabled=True,notes=None,next_start=None):
    import torch
    if type(enabled) is not bool:raise ValueError('连续同音保护须为布尔值')
    if scores.ndim!=1 or len(scores)!=128:raise ValueError('Expected128absolute MIDI scores')
    from .note_repetition import checked_run
    run=checked_run(pitches,notes,next_start);last=pitches[-1] if pitches else None
    adjusted=scores.clone();triggered=enabled and run>=MAX_SAME_PITCH
    if triggered:
        adjusted[last]=float('-inf')
        if not torch.isfinite(adjusted).any():raise ValueError('连续同音保护已触发，但当前音域没有其他合法音高；请扩大音域或关闭保护')
    return adjusted,dict(enabled=enabled,triggered=triggered,run_length=run,observed_run_length=checked_run(pitches,notes),max_same_pitch=MAX_SAME_PITCH,time_contiguity_checked=notes is not None,next_contiguity_checked=next_start is not None,
                         excluded_pitch=last if triggered else None,rule='decoder safeguard,not learned composition',
                         changed_selection=triggered and int(scores.argmax())==last)
