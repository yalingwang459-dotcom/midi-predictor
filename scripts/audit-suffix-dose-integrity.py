#!/usr/bin/env python3
"""Verify matched full-arm reproduction and exact training request accounting."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch

def main():
 checks=[]
 for seed in (42,43,44):
  root=Path(f'training/runs/suffix-dose-personal-v38/seed-{seed}');old=Path(f'training/runs/suffix-context-personal-v37/seed-{seed}');new_report=json.loads((root/'evaluation.json').read_text());old_report=json.loads((old/'evaluation.json').read_text())
  assert new_report['data_hash']==old_report['data_hash'] and new_report['initial_sha256']==old_report['initial_sha256']
  reproductions=[]
  for name in ('full.pt','full-last.pt'):
   a=torch.load(root/name,weights_only=True);b=torch.load(old/name,weights_only=True)
   assert a['epoch']==b['epoch'] and a['model'].keys()==b['model'].keys()
   assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
   reproductions.append(dict(path=name,epoch=a['epoch'],all_parameters_bit_identical=True))
  accounting=[]
  for e in new_report['experiments']:
   c=e['requested_context_counts'];assert sum(c.values())==4*104*96
   if e['arm']=='full':assert all(c[str(k)]==0 for k in (1,4,16))
   accounting.append(dict(arm=e['arm'],requested_context_counts=c,realized_short_request_fraction=sum(c[str(k)] for k in (1,4,16))/sum(c.values())))
  checks.append(dict(seed=seed,full_arm_reproduction=reproductions,accounting=accounting,checkpoint_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.pt'))}))
 report=dict(checks=checks,scope='Exact full-control parameter reproduction and source request accounting. Short requests remain naturally shorter if fewer source notes exist. Integrity evidence, not musical-quality evaluation.')
 Path('training/reports/suffix-dose-personal-v38-integrity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([{k:v for k,v in c.items() if k!='checkpoint_sha256'} for c in checks],indent=2))
if __name__=='__main__':main()
