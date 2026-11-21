"""Verified TRAIN-only span admission and work-uniform/target-uniform source sampler."""
import gzip,json,bisect
from .studio_task_learning import sha

def admit_spans(root):
 path=root/'training/research-archives/studio-spans-v236/candidates.json.gz';admission=json.loads((root/'training/reports/studio-spans-v236-admission.json').read_text());verification=root/'training/reports/studio-spans-v236-verification.json';assert admission['research_training_admitted'] and sha(path)==admission['candidate_sha256'] and sha(verification)==admission['verification_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));train=[l for l in rows if l['split']=='train_candidate'];reserved=[l for l in rows if l['split']=='reserved_candidate'];assert len(train)==1312 and sum(len(l['targets']) for l in train)==73017;assert len(reserved)==118 and sum(len(l['targets']) for l in reserved)==5116;assert {l['group'] for l in train}==set(admission['train_work_groups']);assert not ({l['group'] for l in train}&set(admission['reserved_work_groups']));return train,reserved

def work_index(lines):
 result={}
 for li,line in enumerate(lines):
  if line.get('split')!='train_candidate':raise ValueError('Sampler requires TRAIN-only lines')
  work=line['work'];entry=result.setdefault(work,dict(lines=[],ends=[]));count=len(line['targets'])
  if count<1:raise ValueError('Empty source span')
  entry['lines'].append(li);entry['ends'].append((entry['ends'][-1] if entry['ends'] else 0)+count)
 return result

def locate(entry,position):
 if type(position) is not int or not 0<=position<entry['ends'][-1]:raise ValueError('Invalid source target index')
 k=bisect.bisect_right(entry['ends'],position);return entry['lines'][k],position-(entry['ends'][k-1] if k else 0)
