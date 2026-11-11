"""Source-derived motion categories for read-only learning diagnostics.

No generated note is modified. Distances are semitones, not harmonic labels.
"""
def observed_motion(tokens):
    pitches = [t['pitch'] for t in tokens if t['pitch'] is not None]
    if not pitches or tokens[-1]['pitch'] is None:
        raise ValueError('Observed prefix must end in attack')
    anchor = pitches[-1]
    same = 0
    for p in reversed(pitches):
        if p != anchor:
            break
        same += 1
    direction = 0 if len(pitches) < 2 else (pitches[-1] > pitches[-2]) - (pitches[-1] < pitches[-2])
    run = 0
    for a, b in zip(pitches[-2::-1], pitches[:0:-1]):
        if direction and (b-a)*direction in (1, 2):
            run += 1
        else:
            break
    return dict(anchor=anchor, direction=direction, step_intervals=run, equal_attacks=same)


def motion_category(delta, direction):
    if direction not in (-1, 1):
        raise ValueError('Directional category requires nonzero observed direction')
    if delta == 0:
        return 'same_pitch'
    if delta*direction < 0:
        return 'opposite_direction'
    if delta*direction in (1, 2):
        return 'same_direction_step'
    return 'same_direction_larger_interval'
