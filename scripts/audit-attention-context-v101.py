#!/usr/bin/env python3
import gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.attack_rollout_diagnostics import diagnose
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/attention-context-v101-training.json';r=json.loads(path.read_text());folder=ROOT/'training/research-archives/attention-context-v101';folder.mkdir(exist_ok=True);models=[]
 for model in r['results']:
  for point in model['learning_curve']:
   for case in point['rollouts']:case['diagnostics']=diagnose(case['events'])
   point['rollout_same24']=sum(c['diagnostics']['longest_same_pitch_run']>=24 for c in point['rollouts']);point['pitch_cycle3_cases']=sum(any(x['maximum_full_repetitions']>=3 for x in c['diagnostics']['pitch_cycles']) for c in point['rollouts']);point['midi_bound_cases']=sum(c['diagnostics']['physical_midi_bound_attacks']>0 for c in point['rollouts']);point['unknown_stops']=sum(c['stopped'] is not None for c in point['rollouts']);point['decision']='FAILED_RAW_ROLLOUT_GATE_NO_PROMOTION' if point['rollout_same24'] or point['pitch_cycle3_cases'] or point['unknown_stops'] else 'STRUCTURAL_ONLY_NOT_MUSIC_APPROVED'
   source=ROOT/'training/runs/attention-context-v101-verified'/f"seed{model['seed']}-step{point['updates']}-resume.pt";raw=source.read_bytes();target=folder/(source.name+'.gz')
   with target.open('wb') as f:
    with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(raw)
   assert gzip.decompress(target.read_bytes())==raw;point['resume_archive']=str(target.relative_to(ROOT));point['resume_uncompressed_sha256']=hashlib.sha256(raw).hexdigest();models.append(dict(seed=model['seed'],updates=point['updates'],**{k:point[k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256','decision']}));print(model['seed'],point['updates'],'train',point['train']['pitch_accuracy'],'val',point['validation']['pitch_accuracy'],'same24',point['rollout_same24'],'cycle',point['pitch_cycle3_cases'],'bounds',point['midi_bound_cases'])
 r['decision']='NO_AUTOMATIC_PROMOTION';path.write_text(json.dumps(r,indent=2)+'\n');(ROOT/'training/weights/research/attention-context-v101.json').write_text(json.dumps(dict(status='RESEARCH_ARCHITECTURE_COMPARISON_NOT_INSTALLED',report=str(path.relative_to(ROOT)),models=models,music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
