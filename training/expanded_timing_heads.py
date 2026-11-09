"""Copy semantic timing classes into a shared larger research output vocabulary."""
import torch
from .register_written_attack import RegisterWrittenModel


def expand_model(state, old_durations, old_waits, durations, waits):
    for old, new in [(old_durations, durations), (old_waits, waits)]:
        if len(set(new)) != len(new) or not set(old).issubset(new) or new[0] != 'UNKNOWN':
            raise ValueError('Invalid timing vocabulary expansion')
    model = RegisterWrittenModel(len(durations), len(waits))
    expanded = {key: value.clone() for key, value in state.items()}
    for head, old, new in [(2, old_durations, durations), (3, old_waits, waits)]:
        weight = torch.zeros(len(new), 48)
        bias = torch.zeros(len(new))
        for source, label in enumerate(old):
            target = new.index(label)
            weight[target] = state[f'heads.{head}.weight'][source]
            bias[target] = state[f'heads.{head}.bias'][source]
        expanded[f'heads.{head}.weight'] = weight
        expanded[f'heads.{head}.bias'] = bias
    model.load_state_dict(expanded)
    return model
