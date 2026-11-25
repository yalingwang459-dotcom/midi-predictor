import importlib.util,json,gzip,hashlib
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('v265',ROOT/'scripts/check-studio-source-runtime-v265.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=json.loads((ROOT/'training/reports/studio-source-runtime-v265.json').read_text());p=ROOT/'training/research-archives/studio-source-runtime-v265/candidate-segments.json.gz';assert m.sha(p)==r['candidate_sha256'];rows=json.loads(gzip.decompress(p.read_bytes()));total=0
for line in rows:
 notes=line['notes'];original=line['source_rows'];assert len(notes)>=17
 assert notes==m.convert(original)
 for n,e in zip(notes,original):assert n['pitch']==e['pitch'] and abs(n['duration_beats']-float(Q(e['duration'])))<1e-8
 for a,b in zip(original,original[1:]):
  bar=Q(a['meter'][0]*4,a['meter'][1]);assert a['meter']==b['meter'];assert Q(b['onset'])+(b['measure_index']-a['measure_index'])*bar==Q(a['onset'])+Q(a['duration']);total+=1
assert total==r['targets'];assert len(rows)==r['segments'];assert r['runtime_parity_checks']==r['future_mutation_checks']==2*(total+len(rows));assert not r['training_admitted']
# Nonzero initial measure phase survives conversion; incomplete gap fails.
sample=[dict(measure_index=7,onset='3',duration='1',pitch=60,meter=[4,4]),dict(measure_index=8,onset='0',duration='1',pitch=62,meter=[4,4])]
assert [n['start_beat'] for n in m.convert(sample)]==[3.,4.]
try:m.convert([sample[0],dict(sample[1],measure_index=9)])
except AssertionError:pass
else:raise AssertionError('gap accepted')
print(json.dumps(dict(segments_verified=len(rows),source_adjacencies_verified=total,phase_and_gap_tests_passed=2,archive_digest_verified=True,training_admitted=False),indent=2))
