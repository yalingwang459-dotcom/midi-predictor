"""Matched last-state residual vs learned attention over observed GRU states."""
import copy,math
import torch
from torch import nn
from .register_written_attack import RegisterWrittenModel


class HistoryReadout(RegisterWrittenModel):
    def __init__(self, durations, waits, mode):
        super().__init__(durations, waits)
        if mode not in ['last', 'history']: raise ValueError('Unknown readout')
        self.mode = mode
        self.query = nn.Parameter(torch.zeros(48))
        self.readout = nn.Linear(48, 48)
        nn.init.zeros_(self.readout.weight); nn.init.zeros_(self.readout.bias)

    def pool(self, outputs, lengths, last):
        if self.mode == 'last': return last + self.query.sum() * 0
        scores = (outputs @ self.query) / math.sqrt(48)
        mask = torch.arange(outputs.shape[1], device=outputs.device)[None, :] >= lengths[:, None]
        weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
        return (outputs * weights[:, :, None]).sum(1)

    def forward(self, x, lengths):
        embedded = torch.cat([self.pitch(x[:, :, 0].long()), self.role(x[:, :, 1].long()), x[:, :, 2:9]], -1)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        hidden = h[-1] + self.readout(self.pool(outputs, lengths, h[-1]))
        return [head(hidden) for head in self.heads]


def restore(checkpoint, durations, waits, mode):
    model = HistoryReadout(durations, waits, mode)
    missing = model.load_state_dict(checkpoint['model'], strict=False)
    assert set(missing.missing_keys) == {'query', 'readout.weight', 'readout.bias'} and not missing.unexpected_keys
    core = [p for n, p in model.named_parameters() if n != 'query' and not n.startswith('readout.')]
    opt = torch.optim.AdamW(core, lr=.001)
    opt.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
    opt.add_param_group({'params': [model.query, *model.readout.parameters()]})
    return model, opt
