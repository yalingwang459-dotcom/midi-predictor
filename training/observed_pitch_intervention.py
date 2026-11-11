"""Read-only source-rhythm diagnostic: replace only previously observed pitches.

This is a privileged source timing scaffold, never an inference generation policy.
"""
from .adjacent_written_attack import adjacent_features


def scaffold_features(row, timing, generated):
    previous = row['source_previous_event_index']
    first = previous - len(row['observed']) + 1
    if len(timing) != len(row['observed']):
        raise ValueError('Observed timing length mismatch')
    if any(not isinstance(i, int) or i > previous for i in generated):
        raise ValueError('Future pitch cannot enter observed diagnostic context')
    tokens = [dict(t) for t in row['observed']]
    for index, pitch in generated.items():
        if not isinstance(pitch, int) or not 0 <= pitch <= 127:
            raise ValueError('Invalid diagnostic MIDI pitch')
        if index < first:
            continue
        token = tokens[index - first]
        if token['pitch'] is None:
            raise ValueError('Cannot replace source silence with an attack')
        token['pitch'] = pitch
    return ([a + list(clock) + [0. if t['pitch'] is None else t['pitch'] / 127.]
             for a, clock, t in zip(adjacent_features(tokens), timing, tokens)],
            tokens[-1]['pitch'])
