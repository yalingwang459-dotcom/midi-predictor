"""Verify all causal trial updates, coverage, controls and selected native replays."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
from collections import Counter
import numpy as np,torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-causal-pitch-v302.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/causal-pitch-v302-training.json').read_text());protocol=json.loads((ROOT/'training/reports/causal-pitch-v302-protocol.json').read_text());data=study.load_data();pool=protocol['train_row_ids'];cache=Path('/workspace/pretrained-model-cache/notochord-v282');obj,_=study.study.loader.safe_checkpoint();source=study.study.loader.core_module();previous=json.loads((ROOT/'training/reports/instrument-corpus-v299-training.json').read_text());cases={c['name']:c for c in json.loads((ROOT/'training/reports/instrument-corpus-v298-native-protocol.json').read_text())};total=0;pairs=0;regenerated=0;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 for run in r['results']:
  m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();head=m.projection('p');opt=torch.optim.AdamW(head.parameters(),lr=1e-4);d=data[run['arm']]['instrumental'];rng=random.Random(run['seed']);order=[];cursor=0;epochs=0
  for expected,draws in zip(run['losses'],run['row_draws']):
   ids=[]
   while len(ids)<48:
    if cursor==len(order):order=list(pool);rng.shuffle(order);cursor=0
    take=min(48-len(ids),len(order)-cursor);ids.extend(order[cursor:cursor+take]);cursor+=take
    if cursor==len(order):epochs+=1
   assert ids==draws and all(d['records'][i]['split']=='train_Torinesi' for i in ids);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(d['features'][ids]),d['targets'][ids]);assert float(loss.detach())==expected;loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();total+=1
  counts=Counter(i for ids in run['row_draws'] for i in ids);assert len(counts)==4541 and min(counts.values())==2 and max(counts.values())==3 and epochs==2
  hp=cache/f"v302-{run['arm']}-{run['seed']}-head.safetensors";assert hashlib.sha256(hp.read_bytes()).hexdigest()==run['head_sha256'];state=load_file(str(hp));assert all(torch.equal(v,state[k]) for k,v in head.state_dict().items())
  op=cache/f"v302-{run['arm']}-{run['seed']}-optimizer.pt";assert hashlib.sha256(op.read_bytes()).hexdigest()==run['optimizer_sha256'];saved=torch.load(op,map_location='cpu',weights_only=True);assert saved['updates']==200 and saved['sampler_rng']==rng.getstate() and saved['permutation_order']==order and saved['permutation_cursor']==cursor and saved['complete_epochs']==epochs
  for param,values in opt.state_dict()['state'].items():
   for k,v in values.items():assert torch.equal(v,saved['optimizer']['state'][param][k]) if isinstance(v,torch.Tensor) else v==saved['optimizer']['state'][param][k]
  with torch.inference_mode():
   for conditioning,domains in data.items():
    for domain,dd in domains.items():
     lp=head(dd['features']).log_softmax(-1);pred=lp.argmax(-1);eligible=[i for i,rec in enumerate(dd['records']) if domain=='vocal' or rec['split']=='development_Rieding']
     for metric in run['source'][conditioning][domain]:
      ids=[i for i in eligible if dd['records'][i]['kind']==metric['kind']];assert len(ids)==metric['n'] and int((pred[ids]==dd['targets'][ids]).sum())==metric['correct'];assert abs(float(-lp[ids,dd['targets'][ids]].mean())-metric['mean_nll'])<1e-7
  if run['arm']=='gold':
   old=next(x for x in previous['results'] if x['sampler']=='complete_permutation' and x['arm']=='instrumental' and x['seed']==run['seed']);assert old['head_sha256']==run['head_sha256'] and old['losses']==run['losses'] and old['row_draws']==run['row_draws'];assert old['native']==run['native']['vtip']
  for native_order,outputs in run['native'].items():
   for outcome in outputs:
    assert flags([p['on']['pitch'] for p in outcome['pairs']])==outcome['flags']
    for p in outcome['pairs']:assert p['on']['inst']==p['off']['inst']==1 and p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0 and p['off']['time']>0;pairs+=1
    if run['arm']=='causal' and outcome['name'] in ('old10-stream17','Rieding-movement1-stream17'):
     c=cases[outcome['name']]
     with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
      m.reset()
      for e in c['events']:m.feed(**e)
      torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
      for p in outcome['pairs']:
       on=m.sample(cons=cons,order=native_order,predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order=native_order,predict_end=True).as_dict();m.feed(**off);assert on==p['on'] and off==p['off'];regenerated+=1
 for seed in (17,29):assert next(x for x in r['results'] if x['arm']=='gold' and x['seed']==seed)['row_draws']==next(x for x in r['results'] if x['arm']=='causal' and x['seed']==seed)['row_draws']
 assert r['parent_native']['vtip']==previous['parent_native'];assert total==800
 out=dict(complete=True,optimizer_operations_exactly_replayed=800,known_gold_control_updates_replicated=400,new_causal_training_updates=400,matched_rows_and_all_targets_twice=True,optimizer_sampler_resume_states_verified=True,source_metrics_recomputed=True,gold_controls_exact_v299=True,trained_native_pairs_structurally_verified=pairs,causal_native_pairs_exactly_regenerated=regenerated,parent_vtip_matches_previous=True,promotion=False,scope='Research cache binaries external, not Git backup or final commercial/music clearance.')
 (ROOT/'training/reports/causal-pitch-v302-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
