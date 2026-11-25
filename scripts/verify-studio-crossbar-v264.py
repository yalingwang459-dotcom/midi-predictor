import importlib.util,json,gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('v264',ROOT/'scripts/check-studio-crossbar-v264.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def n(step='C',extra='',dur=1):return f'<note>{extra}<pitch><step>{step}</step><octave>4</octave></pitch><duration>{dur}</duration></note>'
def score(a,b,transpose=''):
 return ('<score-partwise><part-list><score-part id="v"><part-name>Voice</part-name></score-part></part-list><part id="v"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>'+transpose+'</attributes>'+a+'</measure><measure number="2">'+b+'</measure></part></score-partwise>').encode()
x=m.extract(score(n()*4,n('D')+n('E')*3),'v');assert x['witnesses'][0]['kind']=='repeat_exit' and x['witnesses'][0]['crosses_bar']
x=m.extract(score(n()*4,n()*4),'v');assert len(x['witnesses'])==4 and all(w['kind']=='repeat_continue' for w in x['witnesses'])
x=m.extract(score(n()*3,n('D')+n()*3),'v');assert not x['witnesses']
x=m.extract(score(n()*4,'<note><rest/><duration>1</duration></note>'+n()*3),'v');assert not x['witnesses']
x=m.extract(score(n()*3+n('C','<tie type="start"/>'),n('C','<tie type="stop"/>')+n()*3),'v');assert not x['witnesses']
x=m.extract(score(n()*4,n('D')+n()*3,'<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>'),'v');assert x['checks'][0]['pitch']==58
try:m.extract(score(n()*4,n()*4+'<barline><repeat direction="backward"/></barline>'),'v')
except AssertionError:pass
else:raise AssertionError('navigation was admitted')
r=json.loads((ROOT/'training/reports/studio-crossbar-v264.json').read_text());blob=(ROOT/'training/research-archives/studio-crossbar-v264/events.json.gz').read_bytes();assert m.old.sha(blob)==r['events_sha256'];data=json.loads(gzip.decompress(blob));assert sum(len(x['checks']) for x in data)==r['independent_notes_checked']
assert not r['protocol']['training_admitted'] and r['protocol']['optimizer_updates']==0
print(json.dumps(dict(boundary_tests_passed=7,archive_digest_verified=True,independent_notes_checked=r['independent_notes_checked'],counts=r['counts'],crossbar_witnesses=r['crossbar_witnesses']),indent=2))
