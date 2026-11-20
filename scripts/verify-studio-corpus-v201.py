#!/usr/bin/env python3
"""Independently verify archived optimizer counts, hashes and sampling replay."""
import hashlib,io,json,tarfile,sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from training.studio_task_learning import load_candidates,sha,LENGTHS
train,_,_=load_candidates(root);rp=root/'training/reports/studio-corpus-v201.json';r=json.loads(rp.read_text());pp=root/'training/reports/studio-corpus-v201-protocol.json';assert sha(pp)==r['protocol_sha256'];protocol=json.loads(pp.read_text());archive=root/'training/research-archives/studio-corpus-v201/recoverable-v201.tar.gz';assert sha(archive)==r['archive_sha256'];works={}
for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
coverage=[]
with tarfile.open(archive) as f:
 for run in r['runs']:
  seed=run['seed'];data=f.extractfile(f'seed-{seed}-1024.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());assert all(row['gradient_norm']>0 for row in ck['curve']);parent=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(parent).hexdigest()==protocol['parents'][str(seed)]
  g=torch.Generator().manual_seed(201000+seed);seen=set()
  for _ in range(1024):
   for work in sorted(works):
    choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(train[li]['targets']),(12,),generator=g).tolist();torch.randint(len(LENGTHS),(12,),generator=g);seen.update((li,i) for i in ids)
  assert torch.equal(g.get_state(),ck['generator']);coverage.append(dict(seed=seed,queries=61440,unique_source_positions=len(seen),pool_positions=6049))
summary=dict(actual_optimizer_updates_verified=2048,all_optimizer_counters_and_generator_replays_verified=True,archive_entries_and_hashes_verified=True,coverage=coverage,trainer_sha256=sha(root/'scripts/train-studio-corpus-v201.py'),batch_helper_sha256=sha(root/'training/batched_midi_queries.py'),pilot_effective=False,music_quality_verified=False,promoted=False,installed=False)
(root/'training/reports/studio-corpus-v201-verification.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
