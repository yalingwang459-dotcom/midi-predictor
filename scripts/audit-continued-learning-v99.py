#!/usr/bin/env python3
"""Preserve every predeclared continuation milestone and raw-loop diagnosis."""
import gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.attack_rollout_diagnostics import diagnose
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/continued-learning-v99-training.json';r=json.loads(path.read_text());folder=ROOT/'training/research-archives/continued-learning-v99';folder.mkdir(exist_ok=True);models=[]
 for model in r['results']:
  for point in model['learning_curve']:
   for case in point['rollouts']:case['diagnostics']=diagnose(case['events'])
   point['rollout_same24']=sum(c['diagnostics']['longest_same_pitch_run']>=24 for c in point['rollouts']);point['pitch_cycle3_cases']=sum(any(x['maximum_full_repetitions']>=3 for x in c['diagnostics']['pitch_cycles']) for c in point['rollouts']);point['midi_bound_cases']=sum(c['diagnostics']['physical_midi_bound_attacks']>0 for c in point['rollouts']);point['rollout_unknown_stops']=sum(c['stopped'] is not None for c in point['rollouts']);point['decision']='FAILED_RAW_ROLLOUT_GATE_NO_PROMOTION' if point['rollout_same24'] or point['pitch_cycle3_cases'] or point['rollout_unknown_stops'] else 'STRUCTURAL_ONLY_NEEDS_MUSICALITY_REVIEW'
   if not point['baseline']:
    source=ROOT/'training/runs/continued-learning-v99'/f"seed{model['seed']}-step{point['updates']}-resume.pt";raw=source.read_bytes();target=folder/(source.name+'.gz')
    with target.open('wb') as f:
     with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(raw)
    assert gzip.decompress(target.read_bytes())==raw;point['resume_archive']=str(target.relative_to(ROOT));point['resume_uncompressed_sha256']=hashlib.sha256(raw).hexdigest();models.append(dict(seed=model['seed'],updates=point['updates'],**{k:point[k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256','decision']}))
   print(model['seed'],point['updates'],'train',point['train']['pitch_accuracy'],'val',point['validation']['pitch_accuracy'],'same24',point['rollout_same24'],'cycles',point['pitch_cycle3_cases'],'bounds',point['midi_bound_cases'])
 r['decision']='NO_AUTOMATIC_PROMOTION';path.write_text(json.dumps(r,indent=2)+'\n');metadata=dict(status='RESEARCH_CONTINUATION_NOT_INSTALLED_OR_MUSIC_APPROVED',report=str(path.relative_to(ROOT)),protocol='training/reports/continued-learning-v99-protocol.json',source_scope='Personal research; mixed CC BY-SA/Public Domain scores, not commercially admitted',models=models,installed=False,music_quality_verified=False);(ROOT/'training/weights/research/continued-learning-v99.json').write_text(json.dumps(metadata,indent=2)+'\n')
if __name__=='__main__':main()
