import importlib.util,json,gzip,hashlib,tarfile,io
from pathlib import Path
p=Path(__file__).resolve().parents[1];sp=importlib.util.spec_from_file_location('v263',p/'scripts/prepare-studio-lieder-catalog-v263.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def score(notes):
 return ('<score-partwise><part-list><score-part id="v"><part-name>Voice</part-name></score-part><score-part id="p"><part-name>Piano</part-name></score-part></part-list><part id="v"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'+notes+'</measure></part><part id="p"/></score-partwise>').encode()
def n(step='C',extra='',duration=1):return f'<note>{extra}<pitch><step>{step}</step><octave>4</octave></pitch><duration>{duration}</duration><lyric><text>x</text></lyric></note>'
base=n()*4
assert m.inspect(score(base+n('D')))['witnesses'][0]['kind']=='repeat_exit'
assert m.inspect(score(base+n()))['witnesses'][0]['kind']=='repeat_continue'
for separator in ['<note><rest/><duration>1</duration></note>', '<forward><duration>1</duration></forward>',n('C','<tie type="start"/>'),n('C','<grace/>',0)]:
 assert not m.inspect(score(n()*2+separator+n()*2+n('D')))['witnesses']
assert not m.inspect(score(n()+n('E','<chord/>')+n()*3+n('D')))['witnesses']
assert not m.inspect(score(base+n('D')+'<barline><repeat direction="backward"/></barline>'))['witnesses']
r=json.loads((p/'training/reports/studio-lieder-v263.json').read_text());proto=json.loads((p/'training/reports/studio-lieder-v263-protocol.json').read_text());d=p/'training/research-archives/studio-lieder-v263'
for field,name in [('catalog_sha256','catalog.json.gz'),('witnesses_sha256','within-measure-witnesses.json.gz'),('archive_sha256','source-metadata-evidence.tar.gz')]:assert m.sha((d/name).read_bytes())==r[field]
catalog=json.loads(gzip.decompress((d/'catalog.json.gz').read_bytes()));ws=json.loads(gzip.decompress((d/'within-measure-witnesses.json.gz').read_bytes()))
assert len(catalog)==r['score_files'];assert len(ws)==r['total_witnesses']
groups={}
for x in catalog:
 groups.setdefault(x['composer_family'],set()).add(x['split'])
assert all(len(x)==1 for x in groups.values())
rebuilt=[]
with tarfile.open(d/'source-metadata-evidence.tar.gz') as t:
 for i,row in enumerate(r['pilot_results']):
  raw=t.extractfile(row['local_path']).read();assert m.sha(raw)==row['sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['git_blob'];assert row['split']=='train_source_candidate_NOT_admitted'
  if row['eligible_voice']:
   out=m.inspect(raw);rebuilt.extend(dict(source=i,**w) for w in out['witnesses'])
assert rebuilt==ws
assert not r['models_loaded'] and r['optimizer_updates']==0 and not r['training_admitted']
print(json.dumps({'boundary_checks':8,'archived_sources_verified':len(r['pilot_results']),'witnesses_reproduced':len(ws),'composer_family_split_disjoint':True,'score_files':r['score_files'],'composer_names':r['composer_names'],'eligible_voice_scores':r['eligible_voice_scores'],'coverage':r['coverage']},indent=2))
