#!/usr/bin/env python3
"""Audit matched replay, expanded heads, all snapshots and raw trajectory outcomes."""
import gzip,hashlib,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_rollout_diagnostics import diagnose
from training.fixed_size_batches import full_batches

def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
 path=ROOT/'training/reports/horn-expansion-v106-training.json';r=json.loads(path.read_text());assert r['complete'] and r['new_optimizer_updates']==2048;p=r['protocol'];rows=[]
 for name in ['spacing-events-v90','division-sources-v96','horn-studies-v105']:rows.extend(json.loads(line) for line in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 oldtrain=[i for i,x in enumerate(rows) if x['canonical_work'] in p['old_training_work_groups']];new=[i for i,x in enumerate(rows) if x['split_group']==p['new_collection_group']];assert(len(oldtrain),len(new))==(5984,11416);summaries=[];models=[]
 for arm in r['results']:
  main=hashlib.sha256();supp=hashlib.sha256();expected={};pool=new if arm['variant']=='expanded' else oldtrain
  for step,((_,a),(_,b)) in enumerate(zip(full_batches(oldtrain,arm['seed'],512,64),full_batches(pool,arm['seed']+100000,512,64)),1):
   assert len(a)==len(b)==64;main.update(json.dumps(a,separators=(',',':')).encode()+b'\n');supp.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
   if step in [256,512]:expected[step]=(main.hexdigest(),supp.hexdigest())
  assert arm['parameters']==29675 and arm['main_schedule_sha256']==main.hexdigest() and arm['supplement_schedule_sha256']==supp.hexdigest();assert arm['actual_record_exposures']==({'old':65536} if arm['variant']=='old_only' else {'old':32768,'new':32768})
  for point in arm['learning_curve']:
   file=ROOT/point['weight_path'];assert sha(file.read_bytes())==point['weight_sha256'];cases=[diagnose(c['events']) for c in point['rollouts']];summary=dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],cases=len(cases),train_old_pitch_accuracy=point['train_old']['pitch_accuracy'],train_new_pitch_accuracy=point['train_new']['pitch_accuracy'],validation_pitch_accuracy=point['validation']['pitch_accuracy'],same24=sum(c['longest_same_pitch_run']>=24 for c in cases),persistent_cycle_cases=sum(any(v['maximum_full_repetitions']*v['period_attacks']>=24 for v in c['pitch_cycles']) for c in cases),bound_cases=sum(c['physical_midi_bound_attacks']>0 for c in cases),unknown_stops=sum(c['stopped'] is not None for c in point['rollouts']),case_diagnostics=cases);summaries.append(summary);print({k:v for k,v in summary.items() if k!='case_diagnostics'},flush=True)
   if point['baseline']:continue
   raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');assert ck['trial_updates']==point['updates'] and ck['variant']==arm['variant'] and ck['seed']==arm['seed'];weights=load_file(str(file));assert all(torch.equal(v,weights[k]) for k,v in ck['model'].items());assert all(int(state['step'])==point['updates'] for state in ck['optimizer']['state'].values());assert expected[point['updates']]==(point['main_schedule_sha256'],point['supplement_schedule_sha256']);models.append(dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],**{k:point[k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256']}))
 for seed in [17,29]:
  arms=[a for a in r['results'] if a['seed']==seed];assert arms[0]['initial_state_sha256']==arms[1]['initial_state_sha256'] and arms[0]['main_schedule_sha256']==arms[1]['main_schedule_sha256'];assert arms[0]['learning_curve'][0]==arms[1]['learning_curve'][0]
 out=dict(all_checks_passed=True,checkpoint_and_optimizer_checks=8,matched_common_replay_and_initial_states=2,exact_total_training_rows_per_arm=65536,new_rows_in_each_expanded_arm=32768,all_milestones=summaries,music_quality_verified=False,installed=False);(ROOT/'training/reports/horn-expansion-v106-audit.json').write_text(json.dumps(out,indent=2)+'\n');(ROOT/'training/weights/research/horn-expansion-v106.json').write_text(json.dumps(dict(status=r['decision'],models=models,report=str(path.relative_to(ROOT)),music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
