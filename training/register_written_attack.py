"""Observed register input with matched zero-channel control; no output rules."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .meter_written_attack import MeterWrittenModel
from .relative_written_attack import masked_heads
from .adjacent_written_attack import adjacent_features, rollout as original_rollout


class RegisterWrittenModel(MeterWrittenModel):
    def __init__(self, durations, waits):
        super().__init__(durations, waits)
        self.rnn = nn.GRU(31, 48, batch_first=True)

    def forward(self, x, lengths):
        embedded = torch.cat([self.pitch(x[:, :, 0].long()), self.role(x[:, :, 1].long()),
                              x[:, :, 2:3], x[:, :, 3:8], x[:, :, 8:9]], -1)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return [head(hidden[-1]) for head in self.heads]


def restore(checkpoint, durations, waits):
    """Independent core + optimizer restore, zero-padding only added input column."""
    model = RegisterWrittenModel(durations, waits)
    state = {k: value.clone() for k, value in checkpoint['model'].items()}
    weight = state['rnn.weight_ih_l0']
    assert weight.shape == (144, 30)
    state['rnn.weight_ih_l0'] = F.pad(weight, (0, 1))
    model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    saved = copy.deepcopy(checkpoint['optimizer'])
    names = [name for name, _ in model.named_parameters()]
    assert len(saved['param_groups']) == 1 and len(saved['param_groups'][0]['params']) == len(names)
    param_id = saved['param_groups'][0]['params'][names.index('rnn.weight_ih_l0')]
    for key in ['exp_avg', 'exp_avg_sq']:
        assert saved['state'][param_id][key].shape == (144, 30)
        saved['state'][param_id][key] = F.pad(saved['state'][param_id][key], (0, 1))
    optimizer.load_state_dict(saved)
    return model, optimizer


def features(tokens, enabled):
    base = adjacent_features(tokens)
    # Inference helper expects pitch/role/duration features followed by its clock.
    # Put register before the clock here; rollout wrapper rearranges explicitly.
    return [x + [0. if not enabled or t['pitch'] is None else t['pitch'] / 127.]
            for x, t in zip(base, tokens[-64:])]


def extended_views(rows, views, enabled):
    return [[x + [0. if not enabled or t['pitch'] is None else t['pitch'] / 127.]
             for x, t in zip(view, row['observed'])] for row, view in zip(rows, views)]


def batch(rows, ids, views, dv, wv):
    from fractions import Fraction
    lengths = torch.tensor([len(views[i]) for i in ids])
    x = torch.zeros(len(ids), int(max(lengths)), 9)
    x[:, :, 1] = 5
    for at, i in enumerate(ids):
        x[at, :len(views[i])] = torch.tensor(views[i])
    anchors = torch.tensor([rows[i]['observed'][-1]['pitch'] for i in ids])
    waits = [str(sum((Fraction(t['written_duration_quarters']) for t in rows[i]['target_intervening_timing']), Fraction(0))) for i in ids]
    y = torch.tensor([[rows[i]['target']['pitch'] - rows[i]['observed'][-1]['pitch'] + 127,
                       int(rows[i]['target']['role'] == 'grace'),
                       dv.get(rows[i]['target']['written_duration_quarters'], 0), wv.get(wait, 0)]
                      for i, wait in zip(ids, waits)])
    return x, lengths, y, anchors


def evaluate(model, rows, ids, views, dv, wv):
    correct = [0] * 4
    joint, nll = 0, 0.
    perwork = {}
    model.eval()
    with torch.no_grad():
        for at in range(0, len(ids), 128):
            chunk = ids[at:at + 128]
            x, n, y, anchors = batch(rows, chunk, views, dv, wv)
            heads = masked_heads(model, x, n, anchors, 'relative')
            pred = torch.stack([head.argmax(-1) for head in heads], -1)
            correct = [c + int((pred[:, j] == y[:, j]).sum()) for j, c in enumerate(correct)]
            joint += int((pred == y).all(-1).sum())
            nll += sum(float(F.cross_entropy(head, y[:, j], reduction='sum')) for j, head in enumerate(heads))
            for k, i in enumerate(chunk):
                v = perwork.setdefault(rows[i]['canonical_work'], dict(n=0, pitch_correct=0))
                v['n'] += 1
                v['pitch_correct'] += int(pred[k, 0] == y[k, 0])
    return dict(n=len(ids), pitch_accuracy=correct[0] / len(ids), role_accuracy=correct[1] / len(ids),
                duration_accuracy=correct[2] / len(ids), wait_accuracy=correct[3] / len(ids),
                joint_accuracy=joint / len(ids), sum_head_nll=nll / len(ids), per_work=perwork)


def rollout(model, row, timing, state, durations, waits, enabled, attacks=96, pitch_policy=None):
    # v103 appends the five clock values to supplied pitch/role/duration features.
    # Reorder register into the ninth column without changing clock arithmetic.
    model.eval()
    class ClockOrder(nn.Module):
        def forward(self, x, lengths):
            return model(torch.cat([x[:, :, :3], x[:, :, 4:9], x[:, :, 3:4]], -1), lengths)
    return original_rollout(ClockOrder(), row, timing, state, durations, waits, 'adjacent', attacks,
                            feature_function=lambda tokens: features(tokens, enabled), pitch_policy=pitch_policy)
