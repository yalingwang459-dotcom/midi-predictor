#!/usr/bin/env python3
"""All frozen milestones, exact provenance/optimizer/sampling checks, raw diagnostics."""
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from fractions import Fraction

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.attack_rollout_diagnostics import diagnose
from training.fixed_update_batches import fixed_batches


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    report_path = ROOT / 'training/reports/adjacent-intervals-v103-training.json'
    r = json.loads(report_path.read_text())
    assert r['complete'] and r['optimizer_updates'] == 4096
    p = r['protocol']
    rows = []
    for name, key in [('spacing-events-v90', 'data_sha256'), ('division-sources-v96', 'new_record_sha256')]:
        raw = gzip.decompress((ROOT / f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes())
        assert sha(raw) == p[key]
        rows.extend(json.loads(line) for line in raw.splitlines())
    train = [i for i, row in enumerate(rows) if row['canonical_work'] in p['expanded_train_work_groups']]
    expected = {}
    for seed in p['seeds']:
        digest = hashlib.sha256()
        for step, (_, ids) in enumerate(fixed_batches(train, seed, 1024, p['batch']), 1):
            digest.update(json.dumps(ids, separators=(',', ':')).encode() + b'\n')
            if step in p['checkpoints']:
                expected[seed, step] = digest.hexdigest()
    summaries, models = [], []
    for arm in r['results']:
        assert arm['parameters'] == 29090
        for point in arm['learning_curve']:
            assert point['schedule_sha256'] == expected[arm['seed'], point['updates']]
            path = ROOT / point['weight_path']
            assert sha(path.read_bytes()) == point['weight_sha256']
            raw = gzip.decompress((ROOT / point['resume_archive']).read_bytes())
            assert sha(raw) == point['resume_uncompressed_sha256']
            ck = torch.load(io.BytesIO(raw), weights_only=False, map_location='cpu')
            assert ck['updates'] == point['updates'] and ck['seed'] == arm['seed'] and ck['variant'] == arm['variant']
            assert all(int(v['step']) == point['updates'] for v in ck['optimizer']['state'].values())
            weights = load_file(str(path))
            assert all(torch.equal(v, weights[k]) for k, v in ck['model'].items())
            cases = [diagnose(case['events']) for case in point['rollouts']]
            summary = dict(seed=arm['seed'], variant=arm['variant'], updates=point['updates'],
                           cases=len(cases), train_pitch_accuracy=point['train']['pitch_accuracy'],
                           validation_pitch_accuracy=point['validation']['pitch_accuracy'],
                           same24=sum(c['longest_same_pitch_run'] >= 24 for c in cases),
                           pitch_cycle3_cases=sum(any(v['maximum_full_repetitions'] >= 3 for v in c['pitch_cycles']) for c in cases),
                           persistent_pitch_cycle_cases=sum(any(v['maximum_full_repetitions'] * v['period_attacks'] >= 24 for v in c['pitch_cycles']) for c in cases),
                           bound_cases=sum(c['physical_midi_bound_attacks'] > 0 for c in cases),
                           bound_attacks=sum(c['physical_midi_bound_attacks'] for c in cases),
                           unknown_stops=sum(c['stopped'] is not None for c in point['rollouts']),
                           case_diagnostics=cases)
            summaries.append(summary)
            print({k: v for k, v in summary.items() if k != 'case_diagnostics'}, flush=True)
            models.append(dict(seed=arm['seed'], variant=arm['variant'], updates=point['updates'],
                               **{k: point[k] for k in ['weight_path', 'weight_sha256', 'resume_archive', 'resume_uncompressed_sha256']}))
        if arm['variant'] == 'anchor':
            assert all(point['historical_control_exact'] for point in arm['learning_curve'])
    for seed in p['seeds']:
        arms = [a for a in r['results'] if a['seed'] == seed]
        assert arms[0]['schedule_sha256'] == arms[1]['schedule_sha256']
        assert arms[0]['record_exposures'] == arms[1]['record_exposures']
    lookup = {(row['canonical_work'], row['source_line'], row['source_target_event_index']): i for i, row in enumerate(rows)}
    links = {(row['canonical_work'], row['source_line'], row['source_previous_event_index']): i for i, row in enumerate(rows)}
    references = []
    for k, item in enumerate(p['roster']):
        index = lookup[item['canonical_work'], item['source_line'], item['source_target_event_index']]
        events, source_indices = [], []
        for _ in range(96):
            row = rows[index]
            wait = str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']), Fraction(0)))
            events.append(dict(**row['target'], wait_quarters=wait))
            source_indices.append(row['source_target_event_index'])
            following = links.get((row['canonical_work'], row['source_line'], row['source_target_event_index']))
            if following is None:
                break
            assert rows[following]['observed'][-1] == row['target']
            index = following
        references.append(dict(roster_index=k, canonical_work=item['canonical_work'], source_line=item['source_line'],
                               events=events, source_target_indices=source_indices, diagnostics=diagnose(events), complete96=len(events)==96))
    (ROOT / 'training/reports/adjacent-intervals-v103-source-reference.json').write_text(json.dumps(dict(
        scope='Secondary descriptive reference audit; source future only here, never in prediction/training selection. Short repeated motives are not automatically errors. Incomplete source tails are not padded.',
        references=references), indent=2) + '\n')
    audit = dict(source_reference_report='training/reports/adjacent-intervals-v103-source-reference.json', all_checks_passed=True, weight_and_optimizer_checks=12, exact_historical_control_points=6,
                 matched_schedule_checks=12, all_milestones=summaries, music_quality_verified=False, installed=False)
    (ROOT / 'training/reports/adjacent-intervals-v103-audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    manifest = dict(status='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION', report=str(report_path.relative_to(ROOT)),
                    models=models, music_quality_verified=False, installed=False)
    (ROOT / 'training/weights/research/adjacent-intervals-v103.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
