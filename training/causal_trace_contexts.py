"""Reconstruct pre-decision contexts from archived events; no corrective policy."""
from .adjacent_written_attack import adjacent_features
from .observed_meter import advance, vector
import struct


def causal_contexts(row, timing, state, events):
    context = [dict(t) for t in row['observed']]
    clock = [list(t) for t in timing]
    meter, phase = state['meter'], state['phase_quarters']
    if len(context) != len(clock):
        raise ValueError('Observed clock mismatch')
    for event in events:
        view = [a+b+[0. if t['pitch'] is None else t['pitch']/127.]
                for a,b,t in zip(adjacent_features(context),clock,context)]
        yield view, [dict(t) for t in context]
        phase = advance(meter,phase,context[-1])
        if event['wait_quarters'] != '0':
            rest = dict(role='rest',pitch=None,written_duration_quarters=event['wait_quarters'])
            context.append(rest);clock.append(vector(meter,phase));phase=advance(meter,phase,rest)
        token = {k:event[k] for k in ['role','pitch','written_duration_quarters']}
        context.append(token);clock.append(vector(meter,phase))
        context,clock=context[-64:],clock[-64:]


def suffix_key(view, count, columns):
    if count <= 0 or columns not in (3,8,9):
        raise ValueError('Invalid diagnostic suffix')
    if len(view)<count:
        return None
    # Model-visible suffix components only; not asserted equivalent full inputs.
    return b''.join(struct.pack('<f',float(x)) for row in view[-count:] for x in row[:columns])
