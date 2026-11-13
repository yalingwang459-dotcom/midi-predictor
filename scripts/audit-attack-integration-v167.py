#!/usr/bin/env python3
"""Bounded local alias audit and typed candidate-batch integration checks."""
import gzip,hashlib,json,re,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_candidate_batch import candidate_batch

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 pattern=re.compile(r'(?:Beethoven[^\n]{0,100}(?:[Oo]p[ .:_/-]*(?:40|50)\b|[Oo](?:40|50)/)|Romanze_Opus(?:40|50)|[Rr]omance[^\n]{0,40}(?:40|50))')
 scanned=[];hits=[]
 for p in sorted((ROOT/'training').rglob('*')):
  relative=str(p.relative_to(ROOT))
  if not p.is_file() or not p.name.endswith(('.json','.jsonl','.json.gz','.jsonl.gz')):continue
  if any(v in relative for v in ('v161','v162','v163','v164','v165','v166','v167')):continue
  raw=p.read_bytes();data=gzip.decompress(raw) if p.suffix=='.gz' else raw;text=data.decode();found=pattern.findall(text)
  scanned.append(dict(path=relative,sha256=sha(raw),decoded_bytes=len(data)))
  if found:hits.append(dict(path=relative,matches=found))
 path=ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz';raw=path.read_bytes();expected=json.loads((ROOT/'training/reports/attack-examples-v166.json').read_text());assert sha(raw)==expected['candidate_sha256'];rows=json.loads(gzip.decompress(raw))['rows']
 durations=sorted({r['target']['notated_total_tied_duration_quarters'] for r in rows if r['target']['notated_total_tied_duration_quarters'] is not None},key=Q);waits=sorted({r['target_timing']['intervening_notated_silence_quarters'] for r in rows if r['target_timing'] is not None},key=Q)
 b=candidate_batch(rows,durations,waits);assert b['labels'].shape==(851,4);assert int(b['label_mask'][:,3].sum())==815
 for i,r in enumerate(rows):
  y=b['labels'][i];assert int(y[0])-127+r['observed'][-1]['pitch']==r['target']['pitch']
  assert durations[int(y[2])]==r['target']['notated_total_tied_duration_quarters']
  if b['label_mask'][i,3]:assert waits[int(y[3])]==r['target_timing']['intervening_notated_silence_quarters']
 # Masked placeholder classes must contribute no objective or gradient.
 logits=torch.zeros(851,len(waits),requires_grad=True);loss=torch.nn.functional.cross_entropy(logits,b['labels'][:,3],reduction='none');(loss*b['label_mask'][:,3]).sum().backward();assert torch.count_nonzero(logits.grad[~b['label_mask'][:,3]])==0
 folder=ROOT/'training/research-archives/attack-integration-v167';folder.mkdir(exist_ok=True);manifest=folder/'local-metadata-scan.json';manifest.write_text(json.dumps(scanned,indent=2)+'\n')
 report=dict(scanned_files=len(scanned),decoded_bytes=sum(x['decoded_bytes'] for x in scanned),scan_manifest_sha256=sha(manifest.read_bytes()),alias_pattern=pattern.pattern,alias_hits=hits,source_candidate_sha256=sha(raw),candidate_rows=851,durations=durations,waits=waits,label_decodes_checked=851,known_wait_labels=815,masked_wait_labels=36,masked_wait_gradient_zero=True,role_counts={str(i):int((b['role']==i).sum()) for i in range(7)},schema=b['schema'],training_ready=False,optimizer_updates=0,model_queries=0,installed=False,limits='Known literal alias scan of locally available metadata only; no semantic/all-edition clearance, no missing cloud workspace coverage. Candidate-only vocabularies are not a TRAIN vocabulary or split assignment. New batch API is not wired into legacy model/rollout. Synthetic logits test masking only, not optimizer training or musicality.')
 (ROOT/'training/reports/attack-integration-v167.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
