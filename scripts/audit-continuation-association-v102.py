#!/usr/bin/env python3
"""Audit every fixed milestone and matched schedule; no musicality certification."""
import gzip,hashlib,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.attack_rollout_diagnostics import diagnose
ROOT=Path(__file__).resolve().parents[1]
def main():
 r=json.loads((ROOT/'training/reports/continuation-association-v102-training.json').read_text());assert r['complete'] and r['new_optimizer_updates']==2048;out=[]
 for arm in r['results']:
  for point in arm['learning_curve']:
   cases=[diagnose(c['events']) for c in point['rollouts']];summary=dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],train_pitch_accuracy=point['train']['pitch_accuracy'],validation_pitch_accuracy=point['validation']['pitch_accuracy'],same24=sum(c['longest_same_pitch_run']>=24 for c in cases),cycles=sum(any(p['maximum_full_repetitions']>=3 for p in c['pitch_cycles']) for c in cases),bound_attacks=sum(c['physical_midi_bound_attacks'] for c in cases),cases=len(cases));summary['case_diagnostics']=cases;out.append(summary)
   if not point['baseline']:
    path=ROOT/point['weight_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==point['weight_sha256'];raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert hashlib.sha256(raw).hexdigest()==point['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');saved=load_file(str(path));assert all(torch.equal(saved[k],v) for k,v in ck['model'].items());states=ck['optimizer']['state'];core_ids=ck['optimizer']['param_groups'][0]['params'];assert all(int(states[i]['step'])==point['updates'] for i in core_ids);aux_ids=ck['optimizer']['param_groups'][1]['params'];assert all((int(states[i]['step'])==point['updates']-1024 if arm['variant']=='association' else i not in states) for i in aux_ids)
 for seed in [17,29]:
  arms=[a for a in r['results'] if a['seed']==seed];assert arms[0]['schedule_sha256']==arms[1]['schedule_sha256']
 r['decision']='RESEARCH_ONLY_NO_PROMOTION';(ROOT/'training/reports/continuation-association-v102-training.json').write_text(json.dumps(r,indent=2)+'\n')
 report=dict(all_checks_passed=True,snapshot_hash_and_optimizer_checks=8,matched_schedule_checks=2,all_milestones=out,music_quality_verified=False,installed=False);(ROOT/'training/reports/continuation-association-v102-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([{k:v for k,v in item.items() if k!='case_diagnostics'} for item in out],indent=2))
if __name__=='__main__':main()
