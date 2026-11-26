"""Verify all matched context updates, schedules, source metrics and native traces."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
from collections import Counter
import numpy as np,torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-context-length-v304.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/context-length-v304-training.json').read_text());protocol=json.loads((ROOT/'training/reports/context-length-v304-protocol.json').read_text());data=study.load_data();inst=data['instrumental'];pool=protocol['train_row_ids'];lookup={(d['row'],d['requested_length']):i for i,d in enumerate(inst['records'])};assert protocol['lengths']==[1,2,3,4,8,16];cache=Path('/workspace/pretrained-model-cache/notochord-v282');obj,_=study.prior.loader.safe_checkpoint();source=study.prior.loader.core_module();previous=json.loads((ROOT/'training/reports/causal-pitch-v302-training.json').read_text());cases_list=json.loads((ROOT/'training/reports/context-length-v304-native-protocol.json').read_text());cases={c['name']:c for c in cases_list};selected_names={'legacy-case0-stream17','legacy-case10-stream17','Rieding-movement1-stream17'};total=0;pairs=0;regenerated=0;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);coverage=[]
 for run in r['results']:
  m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();head=m.projection('p');opt=torch.optim.AdamW(head.parameters(),lr=1e-4);rng=random.Random(run['seed']);lrng=random.Random(run['seed']+304000);order=[];cursor=0;epochs=0;lo=[];lc=0
  for loss_value,draws,lengths in zip(run['losses'],run['row_draws'],run['length_draws']):
   ids=[]
   while len(ids)<48:
    if cursor==len(order):order=list(pool);rng.shuffle(order);cursor=0
    take=min(48-len(ids),len(order)-cursor);ids.extend(order[cursor:cursor+take]);cursor+=take
    if cursor==len(order):epochs+=1
   ls=[]
   for _ in ids:
    if run['arm']=='long_control':ls.append(16)
    else:
     if lc==len(lo):lo=[1,2,3,4,8,16];lrng.shuffle(lo);lc=0
     ls.append(lo[lc]);lc+=1
   assert ids==draws and ls==lengths;views=[lookup[i,l] for i,l in zip(ids,ls)];assert all(inst['records'][v]['split']=='train_Torinesi' for v in views);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(inst['features'][views]),inst['targets'][views]);assert float(loss.detach())==loss_value;loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();total+=1
  counts=Counter(i for batch in run['row_draws'] for i in batch);lc_counts=Counter(l for batch in run['length_draws'] for l in batch);assert len(counts)==4541 and min(counts.values())==2 and max(counts.values())==3 and epochs==2
  if run['arm']=='mixed_history':assert lc_counts=={l:1600 for l in (1,2,3,4,8,16)}
  hp=cache/f"v304-{run['arm']}-{run['seed']}-head.safetensors";assert hashlib.sha256(hp.read_bytes()).hexdigest()==run['head_sha256'];state=load_file(str(hp));assert all(torch.equal(v,state[k]) for k,v in head.state_dict().items());op=cache/f"v304-{run['arm']}-{run['seed']}-optimizer.pt";assert hashlib.sha256(op.read_bytes()).hexdigest()==run['optimizer_sha256'];saved=torch.load(op,map_location='cpu',weights_only=True);assert saved['updates']==200 and saved['sampler_rng']==rng.getstate() and saved['length_rng']==lrng.getstate() and saved['order']==order and saved['cursor']==cursor and saved['length_order']==lo and saved['length_cursor']==lc
  for pid,vs in opt.state_dict()['state'].items():
   for k,v in vs.items():assert torch.equal(v,saved['optimizer']['state'][pid][k]) if isinstance(v,torch.Tensor) else v==saved['optimizer']['state'][pid][k]
  with torch.inference_mode():
   for domain,d in data.items():
    lp=head(d['features']).log_softmax(-1);pred=lp.argmax(-1)
    for length,metric in run['source'][domain].items():
     eligible=[i for i,record in enumerate(d['records']) if record['requested_length']==int(length) and (domain=='vocal' or record['split']=='development_Rieding')];assert int((pred[eligible]==d['targets'][eligible]).sum())==metric['correct'];assert abs(float(-lp[eligible,d['targets'][eligible]].mean())-metric['mean_nll'])<1e-7
     for cohort in metric['source_fullhistory_cohorts']:
      ids=[i for i in eligible if d['records'][i]['kind']==cohort['kind']];assert len(ids)==cohort['n'] and int((pred[ids]==d['targets'][ids]).sum())==cohort['correct']
  if run['arm']=='long_control':
   old=next(x for x in previous['results'] if x['arm']=='causal' and x['seed']==run['seed']);assert old['head_sha256']==run['head_sha256'] and old['losses']==run['losses'] and old['row_draws']==run['row_draws']
   for outcome in old['native']['ipvt']:
    name=outcome['name'].replace('old10-','legacy-case10-').replace('old12-','legacy-case12-');current=next(x for x in run['native'] if x['name']==name);assert current['pairs']==outcome['pairs'] and current['flags']==outcome['flags']
  assert len(run['native'])==80
  for d in run['native']:
   assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
   for p in d['pairs']:assert p['on']['inst']==p['off']['inst']==1 and p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0 and p['off']['time']>0;pairs+=1
   if run['arm']=='mixed_history' and d['name'] in selected_names:
    c=cases[d['name']]
    with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
     m.reset()
     for e in c['events']:m.feed(**e)
     torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
     for p in d['pairs']:
      on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on==p['on'] and off==p['off'];regenerated+=1
  coverage.append(dict(arm=run['arm'],seed=run['seed'],unique_targets=len(counts),minimum_exposures=min(counts.values()),requested_lengths=dict(lc_counts)))
 for seed in (17,29):assert next(x for x in r['results'] if x['arm']=='long_control' and x['seed']==seed)['row_draws']==next(x for x in r['results'] if x['arm']=='mixed_history' and x['seed']==seed)['row_draws']
 assert total==800;out=dict(complete=True,optimizer_operations_exact_replayed=800,known_control_updates=400,new_mixed_history_updates=400,old_v302_controls_exact=True,all_targets_twice_matched=True,optimizer_and_two_sampler_resume_states_verified=True,all_view_source_metrics_recomputed=True,trained_native_pairs_structurally_verified=pairs,selected_mixed_native_pairs_exactly_regenerated=regenerated,verification_case_names=sorted(selected_names),coverage=coverage,promotion=False,scope='Fullsource repeatcohorts are descriptive when observedlength<3; no short-input musicality or final-holdout certification.')
 (ROOT/'training/reports/context-length-v304-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
