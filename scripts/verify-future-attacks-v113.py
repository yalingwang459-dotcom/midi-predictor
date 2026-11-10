#!/usr/bin/env python3
"""Independent target reconstruction, schedules, optimizer counters, core export and replays."""
import gzip,hashlib,importlib.util,io,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.future_attack_auxiliary import FutureAttackModel
from training.register_written_attack import RegisterWrittenModel,evaluate,rollout
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);trainmodule=module('train113','scripts/train-future-attacks-v113.py');_,_,rows,old,val,new,views,timings,states,roster,ds,ws,source=trainmodule.setup();r=json.loads((ROOT/'training/reports/future-attacks-v113-training.json').read_text());assert r['complete'] and r['new_optimizer_updates']==2048;run=ROOT/'training/research-archives/future-attacks-v113';raw=gzip.decompress((run/'train-future-targets.json.gz').read_bytes());assert sha(raw)==r['protocol']['targets_sha256'];targets={int(k):v for k,v in json.loads(raw).items()};groups=defaultdict(list)
 for i in old+new:groups[rows[i]['canonical_work'],rows[i]['source_line']].append(i)
 rebuilt={}
 for group,ids in groups.items():
  ids.sort(key=lambda i:rows[i]['source_previous_event_index'])
  for pos,i in enumerate(ids):
   labels=[]
   for h in [2,4,8]:
    chain=ids[pos:pos+h];good=len(chain)==h and all(rows[b]['source_previous_event_index']==rows[a]['source_target_event_index'] and rows[b]['split_group']==rows[a]['split_group'] for a,b in zip(chain,chain[1:]));labels.append(rows[chain[-1]]['target']['pitch']-rows[i]['observed'][-1]['pitch']+127 if good else -100)
   rebuilt[i]=labels
 assert rebuilt==targets and set(targets)==set(old+new) and not set(targets).intersection(val)
 reserved=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text());assert {rows[i]['canonical_work'] for i in targets}.isdisjoint(s['work'] for s in reserved['sources']);expected={}
 for seed in [17,29]:
  md=hashlib.sha256();sd=hashlib.sha256();ld=hashlib.sha256()
  for step,((_,a),(_,b)) in enumerate(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)),1):
   md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
   if step>512:ld.update(np.array([targets[i] for i in a+b],dtype=np.int64).tobytes())
  expected[seed]=md.hexdigest(),sd.hexdigest(),ld.hexdigest()
 dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};replays=[];core_checks=[];prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text())
 for arm in r['results']:
  seed=arm['seed'];path=ROOT/arm['weight_path'];assert sha(path.read_bytes())==arm['weight_sha256'];weights=load_file(str(path));initial=load_file(str(run/f'initial-seed{seed}.safetensors'));assert sha(save(initial))==arm['initial_state_sha256'];parent=next(a for a in prior['results'] if a['variant']=='expanded' and a['seed']==seed)['learning_curve'][-1];parent_weights=load_file(str(ROOT/parent['weight_path']));assert all(torch.equal(initial[k],v) for k,v in parent_weights.items());raw=gzip.decompress((ROOT/arm['resume_archive']).read_bytes());assert sha(raw)==arm['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert ck['updates']==512 and ck['seed']==seed and ck['variant']==arm['variant'];assert expected[seed]==tuple(arm[k] for k in ['main_schedule_sha256','supplement_schedule_sha256','label_schedule_sha256']);full=FutureAttackModel(len(ds),len(ws));full.load_state_dict(ck['model']);assert all(torch.equal(v,weights[k]) for k,v in full.inference_state().items());names=[n for n,_ in full.named_parameters()];opt=ck['optimizer'];ids=opt['param_groups'][0]['params']
  for name,index in zip(names,ids):
   if name.startswith('future.') and arm['variant']=='control':assert index not in opt['state'];assert torch.equal(ck['model'][name],initial[name])
   else:assert int(opt['state'][index]['step'])==512
  if arm['variant']=='future':assert any(not torch.equal(ck['model'][n],initial[n]) for n in initial if n.startswith('future.'))
  core=RegisterWrittenModel(len(ds),len(ws));core.load_state_dict(weights);metrics=evaluate(core,rows,val,views,dv,wv);assert metrics==arm['validation'];assert evaluate(full,rows,val,views,dv,wv)==metrics
  for k in [0,10,20]:
   i=roster[k];actual=rollout(core,rows[i],timings[i],states[i],ds,ws,True);assert all(actual[key]==arm['rollouts'][k][key] for key in actual);replays.append(dict(seed=seed,variant=arm['variant'],old_roster=k,exact=True))
  core_checks.append(dict(seed=seed,variant=arm['variant'],parameters=sum(p.numel() for p in core.parameters()),export_logits_metrics_exact=True,auxiliary_optimizer_updated=arm['variant']=='future'))
 for seed in [17,29]:
  pair=[a for a in r['results'] if a['seed']==seed];assert pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256']
 freshmodule=module('eval113','scripts/evaluate-future-attacks-v113.py');fr,roster,fv,ft,fs=freshmodule.prepare();fresh=json.loads((ROOT/'training/reports/future-attacks-v113-reserved-regression.json').read_text());assert fresh['training_report_sha256']==sha((ROOT/'training/reports/future-attacks-v113-training.json').read_bytes())
 for arm in fresh['results']:
  trained=next(a for a in r['results'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);core=RegisterWrittenModel(len(ds),len(ws));core.load_state_dict(load_file(str(ROOT/trained['weight_path'])));assert evaluate(core,fr,list(range(len(fr))),fv,dv,wv)==arm['source_metrics']
  for result in arm['rollouts']:
   assert freshmodule.summarize(result['cases'])=={k:result[k] for k in freshmodule.summarize(result['cases'])}
   for k in [0,15,29]:
    i=roster[k]['record_index'];actual=rollout(core,fr[i],ft[i],fs[i],ds,ws,True,attacks=result['attacks']);assert all(actual[key]==result['cases'][k][key] for key in actual);replays.append(dict(seed=arm['seed'],variant=arm['variant'],reserved_roster=k,attacks=result['attacks'],exact=True))
 out=dict(all_checks_passed=True,train_labels_independently_reconstructed=len(targets),reserved_works_excluded=True,schedules_and_optimizer_counters_verified=True,cores=core_checks,replays=replays,replay_count=len(replays),installed=False);(ROOT/'training/reports/future-attacks-v113-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(replays))
if __name__=='__main__':main()
