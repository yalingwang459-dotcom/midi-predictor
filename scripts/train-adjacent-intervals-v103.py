#!/usr/bin/env python3
"""Equal-capacity causal anchor vs adjacent-interval training, without correction."""
import gzip
import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from collections import Counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file, save

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.adjacent_written_attack import features_for, rollout
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import masked_heads
from training.fixed_update_batches import fixed_batches


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def setup():
    spec = importlib.util.spec_from_file_location('v99', ROOT / 'scripts/continue-source-learning-v99.py')
    v99 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v99)
    pilot = v99.load_pilot()
    base = pilot.load_base()
    historical = json.loads((ROOT / 'training/reports/continued-learning-v99-training.json').read_text())
    p = historical['protocol']
    rows = []
    for archive, field in [('spacing-events-v90', 'data_sha256'), ('division-sources-v96', 'new_record_sha256')]:
        raw = gzip.decompress((ROOT / f'training/research-archives/{archive}/review-records.jsonl.gz').read_bytes())
        assert sha(raw) == p[field]
        rows.extend(json.loads(line) for line in raw.splitlines())
    train = [i for i, r in enumerate(rows) if r['canonical_work'] in p['expanded_train_work_groups']]
    validation = [i for i, r in enumerate(rows) if r['canonical_work'] in p['validation_work_groups']]
    assert (len(train), len(validation)) == (5984, 1673)
    assert {rows[i]['split_group'] for i in train}.isdisjoint({rows[i]['split_group'] for i in validation})
    anchor, timings, states, hashes = pilot.prepare(rows, base)
    assert hashes == p['source_hashes']
    adjacent = [[a + b for a, b in zip(features_for(row['observed'], 'adjacent'), timing)]
                for row, timing in zip(rows, timings)]
    lookup = {(r['canonical_work'], r['source_line'], r['source_target_event_index']): i for i, r in enumerate(rows)}
    roster = [lookup[r['canonical_work'], r['source_line'], r['source_target_event_index']] for r in p['roster']]
    return base, historical, p, rows, train, validation, {'anchor': anchor, 'adjacent': adjacent}, timings, states, roster


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base, historical, p, rows, train, val, views, timings, states, roster = setup()
    durations, waits = p['durations'], p['waits']
    dv, wv = {v: i for i, v in enumerate(durations)}, {v: i for i, v in enumerate(waits)}
    v97 = json.loads((ROOT / 'training/reports/expanded-corpus-v97-training.json').read_text())
    reference = {}
    for arm in historical['results']:
        for point in arm['learning_curve']:
            reference[arm['seed'], point['updates']] = point
    for arm in v97['results']:
        if arm['variant'] == 'expanded_target':
            reference[arm['seed'], 204] = arm
    run = ROOT / 'training/research-archives/adjacent-intervals-v103'
    run.mkdir(exist_ok=False)
    protocol = dict(p)
    protocol.update(experiment='v103 observed anchor-relative vs adjacent-attack interval representations',
                    variants=['anchor', 'adjacent'], seeds=[17, 29], resume_from_updates=0,
                    maximum_updates=1024, fixed_updates=1024, checkpoints=[204, 512, 1024],
                    optimizer='Fresh independent AdamW per arm; lr .001 weight_decay .01, gradient clip 1',
                    observed_context='Same last up-to-64 notation events, same observed meter and durations; no future input',
                    interval_boundary='First attack in observed window uses missing interval 255, distinct from repeat 127 via role',
                    decoder='Unchanged raw argmax and original head timing codec; physical MIDI bounds only',
                    initialization='Both representations share all identical initial tensors per seed; original 29090 parameters',
                    checkpoint_selection='Every predeclared milestone and both seeds reported, no selection for favorable loops',
                    control='Anchor weights must exactly reproduce v97/v99 snapshots at 204/512/1024',
                    limitations='Narrow seven-work training corpus; held-out source match is not music quality. Same reused 21-case roster per seed; any apparent gain requires fresh cases and listening.',
                    initial_state_sha256={}, reference_weight_sha256={f'{s}-{k}': v['weight_sha256'] for (s, k), v in reference.items()})
    protocol.pop('resumed_models', None)
    protocol.pop('added_updates_per_model', None)
    protocol.pop('optimizer_restored', None)
    protocol.pop('sampler_restored', None)
    protocol_path = ROOT / 'training/reports/adjacent-intervals-v103-protocol.json'
    initials = {}
    for seed in protocol['seeds']:
        torch.manual_seed(seed)
        initials[seed] = MeterWrittenModel(len(durations), len(waits)).state_dict()
        protocol['initial_state_sha256'][str(seed)] = sha(save(initials[seed]))
    protocol_path.write_text(json.dumps(protocol, indent=2) + '\n')
    results = []
    started = time.time()
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            m = MeterWrittenModel(len(durations), len(waits))
            m.load_state_dict(initials[seed])
            assert sha(save(m.state_dict())) == protocol['initial_state_sha256'][str(seed)]
            opt = torch.optim.AdamW(m.parameters(), lr=p['learning_rate'], weight_decay=.01)
            schedule = hashlib.sha256()
            exposures = Counter()
            curve, logs = [], []
            for step, (_, ids) in enumerate(fixed_batches(train, seed, 1024, p['batch']), 1):
                schedule.update(json.dumps(ids, separators=(',', ':')).encode() + b'\n')
                exposures.update(rows[i]['canonical_work'] for i in ids)
                m.train()
                x, n, y, anchors = base.batch(rows, ids, views[variant], dv, wv)
                z = masked_heads(m, x, n, anchors, 'relative')
                loss = sum((1 if j == 0 else .3) * F.cross_entropy(head, y[:, j]) for j, head in enumerate(z))
                assert torch.isfinite(loss)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
                opt.step()
                if step % 256 == 0:
                    logs.append(dict(updates=step, loss=float(loss.detach())))
                    print(seed, variant, logs[-1], flush=True)
                if step in protocol['checkpoints']:
                    if variant == 'anchor':
                        prior = reference[seed, step]
                        prior_path = ROOT / prior['weight_path']
                        assert sha(prior_path.read_bytes()) == prior['weight_sha256']
                        old_weights = load_file(str(prior_path))
                        assert all(torch.equal(v, old_weights[k]) for k, v in m.state_dict().items()), (seed, step, 'control mismatch')
                    tr = base.evaluate(m, rows, train, views[variant], dv, wv)
                    va = base.evaluate(m, rows, val, views[variant], dv, wv)
                    cases = [dict(roster_index=k, **rollout(m, rows[i], timings[i], states[i], durations, waits, variant))
                             for k, i in enumerate(roster)]
                    if variant == 'anchor':
                        assert tr == reference[seed, step]['train'] and va == reference[seed, step]['validation']
                        assert all(all(case[k] == prior[k] for k in case) for case, prior in zip(cases, reference[seed, step]['rollouts']))
                    file = ROOT / f'training/weights/research/adjacent-intervals-v103-{variant}-seed{seed}-step{step}.safetensors'
                    save_file(m.state_dict(), str(file))
                    buf = io.BytesIO()
                    torch.save(dict(model=m.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(),
                                    seed=seed, variant=variant, updates=step, protocol=protocol), buf)
                    checkpoint = run / f'{variant}-seed{seed}-step{step}-resume.pt.gz'
                    checkpoint.write_bytes(gzip.compress(buf.getvalue(), mtime=0))
                    curve.append(dict(updates=step, train=tr, validation=va, rollouts=cases,
                                      weight_path=str(file.relative_to(ROOT)), weight_sha256=sha(file.read_bytes()),
                                      resume_archive=str(checkpoint.relative_to(ROOT)), resume_uncompressed_sha256=sha(buf.getvalue()),
                                      schedule_sha256=schedule.hexdigest(),
                                      historical_control_exact=variant == 'anchor'))
                    print('MILESTONE', seed, variant, step, 'validation', va['pitch_accuracy'],
                          'same24', sum(c['same24'] for c in cases), flush=True)
            results.append(dict(seed=seed, variant=variant, parameters=sum(v.numel() for v in m.parameters()),
                                loss_log=logs, record_exposures=dict(exposures), learning_curve=curve,
                                schedule_sha256=schedule.hexdigest()))
            report = dict(protocol=protocol, results=results, seconds=time.time() - started,
                          optimizer_updates=1024 * len(results), complete=len(results) == 4,
                          music_quality_verified=False, installed=False, decision='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION')
            (ROOT / 'training/reports/adjacent-intervals-v103-training.json').write_text(json.dumps(report, indent=2) + '\n')
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
