"""Explicit research-only admission and shared TRAIN timing vocabulary expansion."""
import gzip,json
import torch
from .studio_task_learning import sha
from .midi_observation import midi_note_history

def admit_repertoire(root):
 p=root/'training/research-archives/studio-repertoire-v205/candidates.json.gz';r=json.loads((root/'training/reports/studio-repertoire-v205.json').read_text());v=json.loads((root/'training/reports/studio-repertoire-v205-verification.json').read_text());assert sha(p)==r['candidate_sha256'];assert v['group_disjoint'] and not v['cross_split_whole_line_duplicates'] and not v['cross_train_reserved_16transition_pattern_candidates'];rows=json.loads(gzip.decompress(p.read_bytes()));train=[x for x in rows if x['split']=='train_candidate'];reserved=[x for x in rows if x['split']=='reserved_candidate'];assert len(train)==10 and sum(len(x['targets']) for x in train)==3998;assert len(reserved)==50 and sum(len(x['targets']) for x in reserved)==4833;assert {x['group'] for x in train}=={'SittH:Op32:complete-collection-all-editions'};assert not {x['group'] for x in train}&{x['group'] for x in reserved}
 for line in train:
  assert line['source_edition_license']=='Creative Commons Attribution-ShareAlike 2.5' and midi_note_history(line['notes'],line['meter'])==line['history']
 return train,reserved

def expand_parent_heads(state,old,new):
 result={k:v.clone() for k,v in state.items()}
 for head,key in ((2,'durations'),(3,'waits'),(4,'deltas')):
  if new[key][:len(old[key])]!=old[key] or len(set(new[key]))!=len(new[key]):raise ValueError('Existing timing class semantics must remain a prefix')
  n=len(old[key]);size=len(new[key]);w=state[f'heads.{head}.weight'];b=state[f'heads.{head}.bias'];assert len(w)==len(b)==n;weight=w.new_zeros(size,w.shape[1]);bias=b.new_full((size,),-8.);weight[:n]=w;bias[:n]=b;result[f'heads.{head}.weight']=weight;result[f'heads.{head}.bias']=bias
 return result
