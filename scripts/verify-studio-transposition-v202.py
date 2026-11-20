#!/usr/bin/env python3
"""Restore archived states and replay source sampling and augmentation draws."""
import io,json,tarfile,hashlib,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,LENGTHS,sha
from training.midi_transposition import SHIFTS
train,_,_=load_candidates(ROOT);rp=ROOT/'training/reports/studio-transposition-v202.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-transposition-v202-protocol.json';protocol=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/reports/studio-corpus-v201.json')==protocol['control_report_sha256'];archive=ROOT/'training/research-archives/studio-transposition-v202/recoverable-v202.tar.gz';assert sha(archive)==r['archive_sha256'];works={}
for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
verified=[]
with tarfile.open(archive) as f:
 for run in r['runs']:
  seed=run['seed'];data=f.extractfile(f'seed-{seed}-1024.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);assert hashlib.sha256(f.extractfile(f'parent-{seed}.pt').read()).hexdigest()==protocol['parents'][str(seed)]
  g=torch.Generator().manual_seed(201000+seed);aug=torch.Generator().manual_seed(202000+seed);counts=Counter();seen=set()
  for step in range(1024):
   for work in sorted(works):
    choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];line=train[li];ids=torch.randint(len(line['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[i] for i in torch.randint(len(LENGTHS),(12,),generator=g).tolist()]
    for index,length in zip(ids,lengths):
     pitches=[n['pitch'] for n in line['notes'][max(0,index-length+1):index+1]]+[line['targets'][index]['pitch']];low=min(pitches);high=max(pitches);allowed=[s for s in SHIFTS if low+s>=0 and high+s<=127];shift=allowed[int(torch.randint(len(allowed),(1,),generator=aug))];counts[str(shift)]+=1;seen.add((li,index))
  assert torch.equal(g.get_state(),ck['generator']) and torch.equal(aug.get_state(),ck['augmentation_generator']);assert dict(counts)==run['shift_counts']==ck['shift_counts'];control=torch.load(ROOT/f'training/research-archives/studio-corpus-v201/seed-{seed}-1024.pt',weights_only=False);assert torch.equal(g.get_state(),control['generator']);verified.append(dict(seed=seed,unique_source_positions=len(seen),queries=sum(counts.values()),shift_counts=dict(counts),control_source_generator_identical=True))
report=dict(actual_updates_verified=2048,all_optimizer_counts_archive_hashes_sampling_and_augmentation_replays_verified=True,runs=verified,trainer_sha256=sha(ROOT/'scripts/train-studio-transposition-v202.py'),augmentation_sha256=sha(ROOT/'training/midi_transposition.py'),pilot_effective=False,music_quality_verified=False,promoted=False,installed=False)
(ROOT/'training/reports/studio-transposition-v202-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
