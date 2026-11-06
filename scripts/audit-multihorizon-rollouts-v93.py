#!/usr/bin/env python3
import gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.attack_rollout_diagnostics import diagnose
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/multihorizon-attacks-v93-training.json';r=json.loads(path.read_text());out=ROOT/'training/research-archives/multihorizon-attacks-v93';out.mkdir(exist_ok=True)
 for model in r['results']:
  for case in model['rollouts']:case['diagnostics']=diagnose(case['events'])
  model['pitch_cycle3_cases']=sum(any(p['maximum_full_repetitions']>=3 for p in c['diagnostics']['pitch_cycles']) for c in model['rollouts']);model['midi_bound_cases']=sum(c['diagnostics']['physical_midi_bound_attacks']>0 for c in model['rollouts']);model['maximum_stepwise_same_direction_notes']=max(c['diagnostics']['longest_stepwise_same_direction_notes'] for c in model['rollouts'])
  model['decision']='FAILED_RAW_ROLLOUT_GATE_NO_PROMOTION' if model['rollout_same24'] or model['pitch_cycle3_cases'] or model['rollout_unknown_stops'] else 'STRUCTURAL_CHECK_ONLY_NOT_MUSIC_APPROVED'
  source=ROOT/'training/runs/multihorizon-attacks-v93'/(model['variant']+'-seed'+str(model['seed'])+'-resume.pt');raw=source.read_bytes();target=out/(source.name+'.gz')
  with target.open('wb') as f:
   with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(raw)
  assert gzip.decompress(target.read_bytes())==raw;model['resume_archive']=str(target.relative_to(ROOT));model['resume_uncompressed_sha256']=hashlib.sha256(raw).hexdigest()
 r['research_training_performed']=True;r['production_corpus_admitted']=False;r['decision']='NO_AUTOMATIC_PROMOTION';path.write_text(json.dumps(r,indent=2)+'\n')
 meta=dict(status='RESEARCH_ONLY_NOT_STUDIO_MODEL',report=str(path.relative_to(ROOT)),protocol='training/reports/multihorizon-attacks-v93-protocol.json',source_scope='Personal research on CC BY-SA editions; not commercially cleared',installed=False,music_quality_verified=False,models=[{k:m[k] for k in ['seed','variant','parameters','weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256','decision']} for m in r['results']]);(ROOT/'training/weights/research/multihorizon-attacks-v93.json').write_text(json.dumps(meta,indent=2)+'\n')
 for m in r['results']:print(m['seed'],m['variant'],m['validation']['pitch_accuracy'],m['rollout_same24'],m['pitch_cycle3_cases'],m['midi_bound_cases'],m['maximum_stepwise_same_direction_notes'])
if __name__=='__main__':main()
