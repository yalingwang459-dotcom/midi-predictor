"""Verify pinned source archive/API claims without executing upstream Python."""
import ast,json,hashlib,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
r=json.loads((ROOT/'training/reports/notochord-v281-source-review.json').read_text());archive=ROOT/'training/research-archives/notochord-v281/upstream-source-evidence.tar.gz';assert sha(archive.read_bytes())==r['source_archive_sha256']
with tarfile.open(archive) as t:
 for row in r['source_manifest']:
  raw=t.extractfile(row['path']).read();assert len(raw)==row['bytes'] and sha(raw)==row['sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['git_blob']
 assert b'MIT License' in t.extractfile('LICENSE').read();tree=ast.parse(t.extractfile('src/notochord/model.py').read())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Notochord');fns={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)};feed=fns['feed'];assert feed.args.kwarg.arg=='kw' and not any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id=='kw' for n in ast.walk(feed));doc=ast.get_docstring(feed);assert '0 indicates a note-off' in doc and 'seconds since previous event' in doc
loader=fns['from_checkpoint'];loads=[n for n in ast.walk(loader) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='load'];assert any(any(k.arg=='weights_only' and isinstance(k.value,ast.Constant) and k.value.value is False for k in n.keywords) for n in loads);state=[n for n in ast.walk(loader) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='load_state_dict'];assert any(any(k.arg=='strict' and isinstance(k.value,ast.Constant) and k.value.value is False for k in n.keywords) for n in state)
sample=fns['sample'];defaults={a.arg:ast.literal_eval(d) for a,d in zip(sample.args.args[-len(sample.args.defaults):],sample.args.defaults) if isinstance(d,ast.Constant)};assert defaults['order']=='vtip' and defaults['predict_end'] is True
assert r['checkpoint_head_metadata']['content_length']==213035415 and not r['checkpoint_head_metadata']['response_body_read'];assert not r['weights_downloaded'] and not r['upstream_python_executed'];out=dict(complete=True,pinned_source_files_verified=len(r['source_manifest']),feed_ignores_extra_kwargs_verified_by_AST=True,event_delta_seconds_and_NoteOff_contract_verified=True,default_native_sampling_order_verified=True,loader_requires_safe_strict_review_verified=True,checkpoint_bytes_confirmed_by_HEAD=213035415,weights_downloaded=False,upstream_code_executed=False,music_quality_verified=False,latency_certified=False)
(ROOT/'training/reports/notochord-v281-source-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
