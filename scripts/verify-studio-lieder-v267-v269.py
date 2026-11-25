"""Recoverable source/training evidence and fixed-budget final verification."""
import json,gzip,tarfile,io,hashlib,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def sha(b):return hashlib.sha256(b).hexdigest()
r267=json.loads((ROOT/'training/reports/studio-lieder-v267.json').read_text());p267=json.loads((ROOT/'training/reports/studio-lieder-v267-protocol.json').read_text());r268=json.loads((ROOT/'training/reports/studio-expanded-v268.json').read_text());r269=json.loads((ROOT/'training/reports/studio-lieder-v269.json').read_text());p269=json.loads((ROOT/'training/reports/studio-lieder-v269-protocol.json').read_text());folder=ROOT/'training/research-archives';archive=folder/'studio-lieder-v269/recoverable-v269.tar.gz'
assert sha(archive.read_bytes())==r269['archive_sha256'];assert r269['complete'] and r269['new_optimizer_updates']==1024;assert r269['protocol_sha256']==sha((ROOT/'training/reports/studio-lieder-v269-protocol.json').read_bytes());assert r268['candidate_sha256']==p269['candidate_sha256'];assert not r268['missing_labels'] and not r268['exact_historical_collisions'];assert not r269['installed'] and not r269['promoted']
assert len(p267['roster'])==37 and all(x['split']=='train_source_candidate_NOT_admitted' for x in p267['roster']);old=json.loads((ROOT/'training/reports/studio-lieder-v263-protocol.json').read_text());assert {x['collection_group'] for x in old['pilot']}.isdisjoint({x['collection_group'] for x in p267['roster']})
source_archive=folder/'studio-lieder-v267/source-evidence.tar.gz';assert sha(source_archive.read_bytes())==r267['archive_sha256']
with tarfile.open(source_archive) as t:
 for x in r267['results']:
  raw=t.extractfile(f"sources/{x['source']:02}.mxl").read();assert sha(raw)==x['source_sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==x['git_blob']
seen=set();counters=[]
with tarfile.open(archive) as t:
 for run in r269['runs']:
  key=(run['arm'],run['seed']);assert key not in seen;seen.add(key);name=f'{key[0]}-{key[1]}-256.pt';raw=t.extractfile(name).read();assert sha(raw)==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False);assert ck['updates']==256;assert ck['protocol_sha256']==r269['protocol_sha256'];assert all(int(s['step'])==256 for s in ck['optimizer']['state'].values());assert all(k in ck for k in ('generator','new_generator','torch_rng'));assert len(ck['curve'])==4;counters.append(dict(arm=key[0],seed=key[1],updates=ck['updates']))
 for seed,digest in p269['parents'].items():assert sha(t.extractfile(f'parent-{seed}.pt').read())==digest
assert seen=={(a,s) for a in p269['arms'] for s in p269['seeds']}
summary=[]
for seed in p269['seeds']:
 item={'seed':seed}
 for arm in p269['arms']:
  run=next(x for x in r269['runs'] if x['seed']==seed and x['arm']==arm);s=run['final']['sketches'];item[arm]=dict(new_source_pitch_accuracy=run['final']['new_source']['pitch_accuracy'],same8=sum(bool(x['same8']) for x in s),ab8=sum(bool(x['alternating8']) for x in s),direction12=sum(bool(x['same_direction12']) for x in s),constant8=sum(bool(x['constant_interval8']) for x in s))
 summary.append(item)
out=dict(complete=True,source_bodies_verified=37,optimizer_counters=counters,all_finals_and_parents_recoverable=True,pilot_screen_passed=r269['pilot_screen_passed'],per_seed=summary,music_quality_verified=False)
(ROOT/'training/reports/studio-lieder-v267-v269-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
