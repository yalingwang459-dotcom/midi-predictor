#!/usr/bin/env python3
"""All register-control endpoints, snapshots, optimizer states and fixed schedules."""
import gzip,hashlib,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.attack_rollout_diagnostics import diagnose
from training.fixed_update_batches import fixed_batches
from training.register_written_attack import RegisterWrittenModel

def sha(raw):return hashlib.sha256(raw).hexdigest()

def main():
 path=ROOT/'training/reports/observed-register-v104-training.json';r=json.loads(path.read_text());assert r['complete'] and r['new_optimizer_updates']==2048;p=r['protocol'];rows=[]
 for name in ['spacing-events-v90','division-sources-v96']:rows.extend(json.loads(line) for line in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 train=[i for i,x in enumerate(rows) if x['canonical_work'] in p['expanded_train_work_groups']];expected={}
 for seed in [17,29]:
  digest=hashlib.sha256()
  for step,(_,ids) in enumerate(fixed_batches(train,seed,1536,p['batch']),1):
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
   if step in [1280,1536]:expected[seed,step]=digest.hexdigest()
 summaries=[];models=[]
 for arm in r['results']:
  assert arm['parameters']==29234 and arm['baseline_metrics_and_raw_trajectories_restored']
  for point in arm['learning_curve']:
   cases=[diagnose(c['events']) for c in point['rollouts']];summary=dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],cases=len(cases),train_pitch_accuracy=point['train']['pitch_accuracy'],validation_pitch_accuracy=point['validation']['pitch_accuracy'],same24=sum(c['longest_same_pitch_run']>=24 for c in cases),persistent_cycle_cases=sum(any(v['maximum_full_repetitions']*v['period_attacks']>=24 for v in c['pitch_cycles']) for c in cases),short_cycle_cases=sum(any(v['maximum_full_repetitions']>=3 for v in c['pitch_cycles']) for c in cases),bound_cases=sum(c['physical_midi_bound_attacks']>0 for c in cases),bound_attacks=sum(c['physical_midi_bound_attacks'] for c in cases),unknown_stops=sum(c['stopped'] is not None for c in point['rollouts']),case_diagnostics=cases);summaries.append(summary);print({k:v for k,v in summary.items() if k!='case_diagnostics'},flush=True)
   if point['baseline']:continue
   file=ROOT/point['weight_path'];assert sha(file.read_bytes())==point['weight_sha256'];raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');assert ck['updates']==point['updates'] and ck['variant']==arm['variant'] and ck['seed']==arm['seed'];weights=load_file(str(file));assert all(torch.equal(weights[k],v) for k,v in ck['model'].items());assert all(int(v['step'])==point['updates'] for v in ck['optimizer']['state'].values());assert point['schedule_sha256']==expected[arm['seed'],point['updates']]
   names=[n for n,_ in RegisterWrittenModel(len(p['durations']),len(p['waits'])).named_parameters()];pid=ck['optimizer']['param_groups'][0]['params'][names.index('rnn.weight_ih_l0')];moments=ck['optimizer']['state'][pid]
   for key in ['exp_avg','exp_avg_sq']:assert moments[key].shape==(144,31)
   if arm['variant']=='zero':
    assert int(torch.count_nonzero(weights['rnn.weight_ih_l0'][:,30]))==0
    assert all(int(torch.count_nonzero(moments[key][:,30]))==0 for key in ['exp_avg','exp_avg_sq'])
   else:assert int(torch.count_nonzero(weights['rnn.weight_ih_l0'][:,30]))>0
   models.append(dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],**{k:point[k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256']}))
 for seed in [17,29]:
  arms=[a for a in r['results'] if a['seed']==seed];assert arms[0]['initial_state_sha256']==arms[1]['initial_state_sha256'];assert arms[0]['schedule_sha256']==arms[1]['schedule_sha256'];assert arms[0]['learning_curve'][0]['rollouts']==arms[1]['learning_curve'][0]['rollouts']
 (ROOT/'training/reports/observed-register-v104-audit.json').write_text(json.dumps(dict(all_checks_passed=True,checkpoints_verified=8,matched_initialization_and_schedule_pairs=2,zero_channel_weights_and_moments_remain_zero=True,register_channel_learned_nonzero_weights=True,all_milestones=summaries,music_quality_verified=False,installed=False),indent=2)+'\n')
 (ROOT/'training/weights/research/observed-register-v104.json').write_text(json.dumps(dict(status='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION',models=models,report=str(path.relative_to(ROOT)),music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
