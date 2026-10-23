#!/usr/bin/env python3
"""Conservative research inventory; no score data or model weights are shipped."""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import warnings
from pathlib import Path

REVISION = '1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35'
spec = importlib.util.spec_from_file_location('harmony_audit', Path(__file__).with_name('audit-human-harmony.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def prepare(root, output):
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError('Unreviewed corpus revision')
    results = []
    corpus = root / 'Corpus/OpenScore-LiederCorpus'
    for analysis in sorted(corpus.rglob('analysis.txt')):
        raw = analysis.read_text()
        header = raw.split('Time Signature:', 1)[0]
        analyst = next((line for line in header.splitlines() if line.startswith('Analyst:')), '')
        entry = dict(work=str(analysis.parent.relative_to(corpus)), analyst=analyst,
                     analysis_sha256=hashlib.sha256(analysis.read_bytes()).hexdigest())
        # Strict subset of original manual-analysis attribution; automatic files excluded.
        if not analyst.startswith('Analyst: Mark Gotham') or 'AugmentedNet' in analyst:
            entry.update(status='excluded', reason='Outside reviewed manual-analysis attribution subset')
        elif 'CC0' not in header or 'OpenScore-Lieder-Corpus' not in header:
            entry.update(status='excluded', reason='No explicit OpenScore CC0 attribution in header')
        elif not analysis.with_name('score.mxl').exists():
            entry.update(status='excluded', reason='No local score pair')
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    result = module.audit(analysis.with_name('score.mxl'), analysis)
                entry.update(result)
                entry['status'] = 'aligned' if not result['alignment_errors'] else 'quarantined'
            except Exception as exc:
                entry.update(status='quarantined', reason=f'{type(exc).__name__}: {exc}')
        results.append(entry)
    # Split at composition (composer/set/title) level; no note-wise random split.
    aligned = [e for e in results if e['status'] == 'aligned']
    hashes = [e['score_sha256'] for e in aligned]
    if len(hashes) != len(set(hashes)):
        raise ValueError('Duplicate scores must be grouped before splitting')
    for e in aligned:
        bucket = int(hashlib.sha256(e['work'].encode()).hexdigest()[:8], 16) % 10
        e['split'] = 'test' if bucket == 0 else 'validation' if bucket == 1 else 'train'
    counts = {s: sum(e['status'] == s for e in results) for s in ('aligned','quarantined','excluded')}
    report = dict(repository='https://github.com/MarkGotham/When-in-Rome', revision=revision,
                  analysis_license='CC-BY-SA-4.0, original analyses only; preserve analyst attribution',
                  score_license='CC0-1.0 per selected analysis headers, OpenScore-Lieder source',
                  purpose='Alignment inventory, not a trained model or musical-quality benchmark',
                  automatic_analysis_files_used=False, counts=counts,
                  aligned_harmonic_events=sum(e['harmonic_events'] for e in aligned),
                  split_counts={s:sum(e['split']==s for e in aligned) for s in ('train','validation','test')},
                  inference_constraint='Human full-score annotations are training supervision; never future-oracle live inputs',
                  limitations=['Attribution filter does not independently verify analysis judgments',
                               'Timing-only audit; ambiguous repeats, pickup offsets and parse failures quarantine',
                               'Same-composer leakage is possible; not a composer-held-out evaluation',
                               'No note-level training samples generated or model trained'], works=results)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'works'},ensure_ascii=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();prepare(args.repository,args.output)
