#!/usr/bin/env python3
"""Audit source-role evidence and retrieval task limitations; no new optimization."""
import sys,json,gzip,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.source_path_model import realize_path
ROOT=Path(__file__).resolve().parents[1]
def main():
 manifest=ROOT/'training/data/repertoire-collection-personal-v45/manifest.json';meta=json.loads(manifest.read_text());roles=collections.defaultdict(collections.Counter)
 # Metadata only; do not open the sealed test example file or run test inference.
 for w in meta['works']:
  if w['split'] not in ('train','validation'):continue
  roles[w['split']+'/'+w['style']][w.get('role','MISSING')]+=1
 memory={name:json.loads(gzip.decompress((ROOT/'training/weights/research'/file).read_bytes())) for name,file in [('v61','source-path-v61-memory.json.gz'),('v64','long-path-v64-memory.json.gz')]};clips=[];prompt=[(0,0,60,24,80),(24,0,62,24,80),(48,0,64,24,80)]
 for report in ('long-path-v64-listening.json','boundary-path-v65-listening.json','chroma-path-v67-listening.json'):
  key=json.loads((ROOT/'training/reports'/report).read_text())
  for c in key['clips']:
   if c['group']!=2:continue
   arm=c['arm'];path=c['paths'][0];r=memory['v61' if arm=='v61' else 'v64'][path['memory_index']];assert r['work']==path['work'];delta=64-r['context'][-1][2];source_prefix=[n[2]+delta for n in r['context'][-3:]];first=realize_path(prompt,r['context'],r['future']);assert first is not None;assert [tuple(n) for n in c['events'][:len(first)]]==first
   clips.append(dict(report=report,label=c['label'],model=arm,source_work=r['work'],user_prefix=[60,62,64],transposed_source_prefix=source_prefix,source_prefix_intervals=[b-a for a,b in zip(source_prefix,source_prefix[1:])],source_horizon=len(r['future']),first_predicted_pitch=c['events'][0][2],interpretation='Prefix mismatch is descriptive, not a proof of wrong or unmusical continuation. True source future is preserved but belongs to another source context.'))
 fields=dict(observed_pitch=True,interval=True,note_duration=True,rest_gap=True,velocity=True,explicit_observed_meter=False,explicit_observed_beat_phase=False,annotated_key=False,formal_phrase_boundary=False,user_style_condition=False)
 report=dict(status='RETRIEVAL_ROUTE_NOT_ACCEPTED_FOR_MUSICALITY',optimizer_updates=0,source_roles={k:dict(v) for k,v in roles.items()},source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),sealed_test_inference=False,current_retrieval_features=fields,second_group_source_contexts=clips,findings=['Source metadata explicitly identifies pop MELODY tracks, traditional single notated parts and classical soprano; do not blame unverified inner-voice extraction for the current failure.','Training ranks source prefix/future associations, while inference attaches another work excerpt through one anchor transposition. This is not direct source-conditioned next-event composition.','Actual source meter and phase are available upstream but absent from the retrieval input; arbitrary32-note cuts are not verified formal phrase boundaries.','The short three-note prompt does not uniquely establish key, style or phrase role. None of these gaps authorizes hard C-major assumptions or forced interval rules.','Earlier relative preferences are not absolute quality approval. Both final candidates are rejected.'],next_gate=['Stop promoting retrieval embedding variants from numerical matching scores alone.','Prepare a source-contiguous generative task retaining observed meter/phase and genuine source labels; preserve chromaticism and legitimate repetitions.','Freeze a confirmation cohort distinct from frequently reused audition prompts before evaluating a replacement.','Validate source-conditioned learning and closed-loop stability, then solicit a limited new listening set only after substantive improvement evidence.'],installed=False)
 (ROOT/'training/reports/melody-task-v68-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(roles=report['source_roles'],contexts=clips),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
