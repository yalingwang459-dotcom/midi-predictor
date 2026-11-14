#!/usr/bin/env python3
"""Recompile historical Bach source using the current causal notation contract."""
import gzip, hashlib, importlib.util, json, re, sys, tarfile
from fractions import Fraction as Q
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.staff_notation_observer import staff_observer_source, read_staff_export
from training.causal_attack_examples import next_attack_examples
from training.visible_current_note import visible_history, visible_vector
from training.score_reference import read_monophonic_midi
from training.tied_notation import resolve_ties
from training.causal_tie_attacks import causal_tie_attacks

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    spec = importlib.util.spec_from_file_location('compiler', ROOT/'scripts/prepare-fresh-evaluation-v112.py')
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    archive = ROOT/'training/research-archives/complete-lines-v119/compiler-evidence.tar.gz'
    out = ROOT/'training/research-archives/cross-work-v184'; out.mkdir(exist_ok=True)
    run = ROOT/'training/runs/cross-work-v184'; run.mkdir(parents=True, exist_ok=True)
    old = json.loads((ROOT/'training/source-candidates/complete-lines-v119/notation-lines.json').read_text())['lines']
    reports=[]; data=[]
    with tarfile.open(archive) as tar:
        for name in ['allemande','corrente','sarabande','bouree']:
            text=tar.extractfile('bach-1013/'+name+'-baseline.ly').read().decode()
            baseline=run/(name+'-baseline'); observed=run/(name+'-observed'); tsv=run/(name+'.tsv')
            helper.compile_source(text, baseline.with_suffix('.ly'), baseline, run)
            end=re.search(r'\\version\s+"[^"]+"',text).end()
            instrumented=text[:end]+'\n'+staff_observer_source(tsv.resolve())+text[end:]
            helper.compile_source(instrumented, observed.with_suffix('.ly'), observed, run)
            assert helper.equal_midi(baseline.with_suffix('.midi'), observed.with_suffix('.midi'))
            streams,identities,anchors=read_staff_export(tsv)
            lines=[e for e in streams.values() if any(x['kind']=='note' for x in e)]
            assert len(lines)==1
            events=lines[0]; resolved,chains=resolve_ties(events)
            examples=next_attack_examples(events,'BachJS:BWV1013'); history=visible_history(events)
            midi=read_monophonic_midi(baseline.with_suffix('.midi'))
            assert [x['pitch'] for x in history]==[x['pitch'] for x in midi['notes']]
            assert all(len(visible_vector(x))==2 for x in history)
            prefix_checks=0; trace=causal_tie_attacks(events)['trace']
            key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
            for row in examples['rows']:
                # Current first-head query must not require later tie continuations.
                moment=key(trace[row['source_current_index']])
                prefix=[e for e in events if key(e)<=moment]
                current=visible_history(prefix)[-1]
                assert current['pitch']==row['observed'][-1]['pitch']
                assert visible_vector(current)==visible_vector(history[prefix_checks])
                prefix_checks+=1
            previous=old['bach-1013:'+name]['original_unfolded_events']
            reports.append(dict(line=name,rows=len(examples['rows']),attacks=len(history),ties=len(chains),
                old_events_identical=events==previous,observer_midi_identical=True,
                native_attack_pitch_order_identical=True,prefix_checks=prefix_checks,
                tsv_sha256=sha(tsv),baseline_midi_sha256=sha(baseline.with_suffix('.midi'))))
            data.append(dict(line=name,work='BachJS:BWV1013',group='BachJS:BWV1013:all-editions',**examples))
            print(name,reports[-1],flush=True)
    raw=json.dumps(data,separators=(',',':')).encode()
    (out/'candidates.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    report=dict(status='CROSS_WORK_SCHEMA_AUDIT_ONLY',works=1,lines=reports,rows=sum(x['rows'] for x in reports),
        source_archive_sha256=sha(archive),candidate_sha256=hashlib.sha256(raw).hexdigest(),
        optimizer_updates=0,models_loaded=False,training_admitted=False,installed=False,
        scope='Historical research TRAIN source, unseen by fresh Op50-only v173-v183 weights; reused regression, not untouched evaluation. Four movements are one work. Boismortier Op40 and reserved evaluation unchanged. No output repair or source-successor labels on generated histories. Vocabulary compatibility and cross-work optimizer trial remain pending.')
    (ROOT/'training/reports/cross-work-v184.json').write_text(json.dumps(report,indent=2)+'\n')
    with tarfile.open(out/'compiler-evidence.tar.gz','w:gz') as tar:
        for path in sorted(run.iterdir()): tar.add(path,arcname=path.name)
    print(json.dumps(report),flush=True)

if __name__=='__main__': main()
