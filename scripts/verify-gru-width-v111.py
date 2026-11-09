#!/usr/bin/env python3
"""Independent saved-model metrics/trajectory and fresh-optimizer/schedule checks."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.wider_register_model import WiderRegisterModel
from training.register_written_attack import evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);spec=importlib.util.spec_from_file_location('v111',ROOT/'scripts/train-gru-width-v111.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=m.setup();r=json.loads((ROOT/'training/reports/gru-width-v111-training.json').read_text());assert r['complete'] and r['new_optimizer_updates']==2048;dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};expected={}
 for seed in [17,29]:
  md=hashlib.sha256();sd=hashlib.sha256()
  for step,((_,a),(_,b)) in enumerate(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)),1):
   assert len(a)==len(b)==64;md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
   if step in [768,1024]:expected[seed,step]=(md.hexdigest(),sd.hexdigest())
 summaries=[];replays=[];timings_report=[];models=[]
 for arm in r['results']:
  for point in arm['learning_curve']:
   path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];weights=load_file(str(path));model=WiderRegisterModel(len(durations),len(waits),arm['width']);model.load_state_dict(weights);assert sum(v.numel() for v in model.parameters())==r['protocol']['parameters'][str(arm['width'])]
   assert evaluate(model,rows,val,views,dv,wv)==point['validation']
   ds=[diagnose(c['events']) for c in point['rollouts']];summary=dict(seed=arm['seed'],width=arm['width'],updates=point['updates'],validation_pitch_accuracy=point['validation']['pitch_accuracy'],sum_head_nll=point['validation']['sum_head_nll'],same24=sum(d['longest_same_pitch_run']>=24 for d in ds),persistent_cycles=sum(any(v['maximum_full_repetitions']*v['period_attacks']>=24 for v in d['pitch_cycles']) for d in ds),bound_cases=sum(d['physical_midi_bound_attacks']>0 for d in ds),unknown_stops=sum(c['stopped'] is not None for c in point['rollouts']),case_diagnostics=ds);summaries.append(summary);print({k:v for k,v in summary.items() if k!='case_diagnostics'},flush=True)
   if not point['baseline']:
    raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');assert ck['width']==arm['width'] and ck['seed']==arm['seed'] and ck['trial_updates']==point['updates'] and ck['source_stream_updates']==point['source_stream_updates'];assert all(torch.equal(v,weights[k]) for k,v in ck['model'].items());assert all(int(v['step'])==point['updates'] for v in ck['optimizer']['state'].values());assert expected[arm['seed'],point['source_stream_updates']]==(point['main_schedule_sha256'],point['supplement_schedule_sha256']);models.append(dict(seed=arm['seed'],width=arm['width'],updates=point['updates'],**{k:point[k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256']}))
    if arm['width']==128:summary['new_head_columns_norm']=float(sum(v[:,48:].norm() for k,v in weights.items() if k.startswith('heads.') and k.endswith('weight')))
   for k in [0,10,20]:
    i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],durations,waits,True);assert all(actual[field]==point['rollouts'][k][field] for field in actual);replays.append(dict(seed=arm['seed'],width=arm['width'],updates=point['updates'],roster_index=k,exact=True))
   if point['updates']==512:
    inputs=[(torch.tensor([views[i]]),torch.tensor([len(views[i])]),torch.tensor([rows[i]['observed'][-1]['pitch']])) for i in val[:32]];times=[];model.eval()
    with torch.no_grad():
     for x,n,a in inputs[:3]:masked_heads(model,x,n,a,'relative')
     for _ in range(3):
      for x,n,a in inputs:
       start=time.perf_counter();z=masked_heads(model,x,n,a,'relative');[head.argmax() for head in z];times.append((time.perf_counter()-start)*1000)
    timings_report.append(dict(seed=arm['seed'],width=arm['width'],samples=len(times),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95))))
 for seed in [17,29]:
  arms=[a for a in r['results'] if a['seed']==seed];assert arms[0]['main_schedule_sha256']==arms[1]['main_schedule_sha256'] and arms[0]['supplement_schedule_sha256']==arms[1]['supplement_schedule_sha256'];assert arms[0]['learning_curve'][0]['rollouts']==arms[1]['learning_curve'][0]['rollouts']
 out=dict(all_checks_passed=True,checkpoint_hash_and_optimizer_checks=8,full_validation_metric_reloads=12,saved_weight_raw_replays=len(replays),replays=replays,all_milestones=summaries,warm_forward_benchmark=dict(scope='Linux CPU preencoded in-memory single-prefix tensors only; excludes feature encoding, model/service startup, IPC/app/audio. NOT Mac500ms certification.',results=timings_report),music_quality_verified=False,installed=False);(ROOT/'training/reports/gru-width-v111-verification.json').write_text(json.dumps(out,indent=2)+'\n');(ROOT/'training/weights/research/gru-width-v111.json').write_text(json.dumps(dict(status='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION',models=models,report='training/reports/gru-width-v111-training.json',verification='training/reports/gru-width-v111-verification.json',music_quality_verified=False,installed=False),indent=2)+'\n');print('VERIFIED',len(replays),flush=True)
if __name__=='__main__':main()
