import importlib.util,json,gzip
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];s=importlib.util.spec_from_file_location('v266',ROOT/'scripts/check-studio-labels-v266.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def e(i,p=60,kind='note',dur='1',**kwargs):return dict(kind=kind,pitch_midi=p,onset_quarters=str(i),duration_quarters=dur,is_grace=False,grace_offset_quarters='0',**kwargs)
a=[e(i) for i in range(16)];assert len(m.raw_spans(a))==1
assert not m.raw_spans(a[:8]+[e(8,None,'rest')]+a[9:])
assert not m.raw_spans(a[:8]+[e(8,64)]+a[8:]) # first chordhead also removed
assert not m.raw_spans(a[:8]+[dict(a[8],is_grace=True)]+a[9:])
assert not m.raw_spans(a[:8]+[e(8,None,'tie')]+a[9:])
assert len(m.raw_spans(a[:8]+[e(8,None,'slur',dur='0')]+a[8:]))==1
r=json.loads((ROOT/'training/reports/studio-labels-v266.json').read_text());p=ROOT/'training/research-archives/studio-labels-v266/labels.json.gz';assert m.sha(p)==r['labels_sha256'];labels=json.loads(gzip.decompress(p.read_bytes()));source=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-source-runtime-v265/candidate-segments.json.gz').read_bytes()));lookup={(d['source'],d['segment']):d for d in source};n=0
for line in labels:
 raw=lookup[line['source'],line['segment']]['source_rows']
 for i,t in enumerate(line['targets']):
  a,b=raw[i:i+2];delta=(b['measure_index']-a['measure_index'])*Q(a['meter'][0]*4,a['meter'][1])+Q(b['onset'])-Q(a['onset']);assert t['pitch']==b['pitch'] and t['pitch_interval']==b['pitch']-a['pitch'];assert Q(t['duration_quarters'])==Q(b['duration']);assert Q(t['onset_delta_quarters'])==delta;assert Q(t['silence_quarters'])==delta-Q(a['duration'])==0;n+=1
assert n==r['targets_verified'];assert len(r['remaining_records_audited'])==24;assert r['unresolved_schema_records']==0
print(json.dumps(dict(boundary_tests_passed=6,source_targets_independently_recomputed=n,missing_timing_labels=r['missing_timing_labels'],historical_records_with_zero_windows=sum(x['windows_checked']==0 for x in r['remaining_records_audited']),training_admitted=False),indent=2))
