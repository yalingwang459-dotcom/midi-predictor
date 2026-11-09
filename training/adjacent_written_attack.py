"""Observed adjacent-attack intervals; no future, inferred key, or pitch rules."""
from .written_attack_model import observed_features
from .relative_written_attack import representation_features, masked_heads
from .observed_meter import advance, vector
import torch


def adjacent_features(tokens):
    """Recompute within the same causal 64-event window used by the anchor control.

    255 means no known interval (silence or first observed attack); role separates
    these. A repeat is explicitly 127, not the missing-interval sentinel.
    Intervening rests/skips/graces do not erase the preceding observed attack.
    """
    selected = tokens[-64:]
    features = observed_features(selected)
    previous = None
    for feature, token in zip(features, selected):
        pitch = token['pitch']
        if pitch is None:
            feature[0] = 255
        else:
            if not 0 <= pitch <= 127:
                raise ValueError('Invalid observed MIDI pitch')
            feature[0] = 255 if previous is None else pitch - previous + 127
            previous = pitch
    if previous is None or selected[-1]['pitch'] is None:
        raise ValueError('Observed prefix must end in attack')
    return features


def features_for(tokens, representation):
    if representation == 'adjacent':
        return adjacent_features(tokens)
    if representation == 'anchor':
        return representation_features(tokens, 'relative')
    raise ValueError('Unknown research representation')


def rollout(model, row, timing, state, durations, waits, representation, attacks=96, feature_function=None, pitch_policy=None):
    """Original v94 raw rollout, changing only observed pitch representation."""
    context = list(row['observed'])
    timing = list(timing)
    meter, phase = state['meter'], state['phase_quarters']
    events = []
    model.eval()
    with torch.no_grad():
        for _ in range(attacks):
            observed = features_for(context, representation) if feature_function is None else feature_function(context)
            features = [a + b for a, b in zip(observed, timing)]
            x = torch.tensor([features])
            heads = masked_heads(model, x, torch.tensor([len(context)]),
                                 torch.tensor([context[-1]['pitch']]), 'relative')
            p, role, duration, wait = [int(head.argmax()) for head in heads]
            if duration == 0 or wait == 0:
                return _result(events, 'unknown_timing_class')
            if pitch_policy is not None:
                p = int(pitch_policy(context))
            phase = advance(meter, phase, context[-1])
            token = dict(role='grace' if role else 'note',
                         pitch=context[-1]['pitch'] + p - 127,
                         written_duration_quarters=durations[duration])
            assert 0 <= token['pitch'] <= 127
            if waits[wait] != '0':
                rest = dict(role='rest', pitch=None, written_duration_quarters=waits[wait])
                context.append(rest)
                timing.append(vector(meter, phase))
                phase = advance(meter, phase, rest)
            context.append(token)
            timing.append(vector(meter, phase))
            context, timing = context[-64:], timing[-64:]
            events.append(dict(**token, wait_quarters=waits[wait]))
    return _result(events, None)


def _result(events, stopped):
    return dict(events=events, stopped=stopped,
                same24=any(len({event['pitch'] for event in events[i:i + 24]}) == 1
                           for i in range(max(0, len(events) - 23))))
