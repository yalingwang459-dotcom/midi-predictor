#!/usr/bin/env python3
"""Reconstruct source features independently and reload every saved research weight."""
import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.meter_written_attack import MeterWrittenModel
from training.adjacent_written_attack import rollout


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = importlib.util.spec_from_file_location('v103', ROOT / 'scripts/train-adjacent-intervals-v103.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base, _, p, rows, train, val, views, timings, states, roster = module.setup()
    dv, wv = {v: i for i, v in enumerate(p['durations'])}, {v: i for i, v in enumerate(p['waits'])}
    for pool in [train, val]:
        for start in range(0, len(pool), 128):
            a = base.batch(rows, pool[start:start + 128], views['anchor'], dv, wv)
            b = base.batch(rows, pool[start:start + 128], views['adjacent'], dv, wv)
            assert all(torch.equal(a[j], b[j]) for j in [1, 2, 3])
            assert torch.equal(a[0][:, :, 1:], b[0][:, :, 1:])
    r = json.loads((ROOT / 'training/reports/adjacent-intervals-v103-training.json').read_text())
    assert r['complete']
    checks = []
    for arm in r['results']:
        for point in arm['learning_curve']:
            model = MeterWrittenModel(len(dv), len(wv))
            model.load_state_dict(load_file(str(ROOT / point['weight_path'])))
            for k in [0, 10, 20]:
                i = roster[k]
                actual = rollout(model, rows[i], timings[i], states[i], p['durations'], p['waits'], arm['variant'])
                expected = point['rollouts'][k]
                assert all(actual[field] == expected[field] for field in actual)
                if arm['variant'] == 'anchor':
                    assert actual == base.rollout(model, rows[i], timings[i], states[i], p['durations'], p['waits'], True)
                checks.append(dict(seed=arm['seed'], variant=arm['variant'], updates=point['updates'], roster_index=k, exact=True))
    out = dict(all_checks_passed=True, all_source_targets_and_nonpitch_inputs_identical=True,
               source_rows_checked=len(train) + len(val), raw_saved_weight_replay_count=len(checks), replays=checks)
    (ROOT / 'training/reports/adjacent-intervals-v103-verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print('Verified all 7657 source rows and', len(checks), 'saved-weight raw rollouts')


if __name__ == '__main__':
    main()
