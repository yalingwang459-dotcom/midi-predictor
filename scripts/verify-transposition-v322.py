"""Validate all augmented labels/invariants and replay2000candidate updates exactly."""
import hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('t',ROOT/'scripts/train-transposition-v322.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t);m=t.m;s=t.s;prev=t.prev
from training.notochord_noteon_task_v317 import generate
from training.studio_task_learning import flags
sp=importlib.util.spec_from_file_location('g',ROOT/'scripts/verify-noteon-task-v317.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g)

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);sources,data,old,obj,core,datasets,lookups,pools=m.setup();aug,alookup=t.load_aug();proto=json.loads((ROOT/'training/reports/transposition-v321-protocol.json').read_text());featureinfo=json.loads((ROOT/'training/reports/transposition-v321-features.json').read_text());pp=ROOT/'training/reports/transposition-v322-protocol.json';p=json.loads(pp.read_text());assert prev.sha(ROOT/'scripts/train-transposition-v322.py')==p['implementation_sha256'];assert prev.sha(ROOT/'training/notochord_noteon_task_v317.py')==p['helper_sha256'];assert prev.sha(ROOT/'training/reports/rehearsal-v320-training.json')==p['control_sha256'];draws=json.loads((ROOT/'training/reports/rehearsal-v320-draws.json').read_text());shifts=json.loads((ROOT/'training/reports/transposition-v322-shifts.json').read_text());assert prev.sha(ROOT/'training/reports/transposition-v322-shifts.json')==p['shifts_sha256'];r=json.loads((ROOT/'training/reports/transposition-v322-training.json').read_text());control=json.loads((ROOT/'training/reports/rehearsal-v320-training.json').read_text())
 parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval();nativefeaturechecks=0;maxerror=0.
 with torch.inference_mode():
  for index,item in enumerate(proto['items']):
   assert item['row'] in pools[item['domain']][item['kind']];ev,on,off=sources.batch([(item['domain'],item['row'],16)]);shift=item['shift'];history=[dict(e,pitch=e['pitch']+shift) for e in ev[0]];assert int(aug['targets'][index])==on[0]['pitch']+shift;assert int(aug['targets'][index])-history[-2]['pitch']==on[0]['pitch']-ev[0][-2]['pitch']
   assert all(a['time']==b['time'] and a['vel']==b['vel'] and a['inst']==b['inst'] and b['pitch']-a['pitch']==shift for a,b in zip(ev[0],history))
   if index in {(j*(len(proto['items'])-1))//47 for j in range(48)}:
    parent.reset()
    for event in history:parent.feed(**event)
    x=(parent.h_proj(parent.h)+parent.instrument_emb(torch.ones(1,1,dtype=torch.long))+parent.vel_emb(torch.tensor([[float(history[-2]['vel'])]]))).tanh().reshape(-1);error=float((x-aug['features'][index]).abs().max());maxerror=max(maxerror,error);assert error<2e-5;nativefeaturechecks+=1
  teacher=parent.projection('p')(old['features'])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();assert s.evaluate(parent.projection('p'),data)==r['parent_source'];cases,_=prev.prior.cases_and_parent();chosen=[c for c in cases if c['name'] in ('legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17')];updates=0;accepted=0;rejected=0;regenerated=0;gates=[]
 for run in r['results']:
  torch.set_num_threads(4);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control')
  for step,draw in enumerate(draws[str(run['seed'])]):
   x,y=t.batch(draw,shifts[str(run['seed'])][step],datasets,lookups,aug,alookup);rawx,rawy=m.batch(draw,'repeat_rehearsal',datasets,lookups);assert torch.equal(x[:24],rawx[:24]) and torch.equal(x[48:],rawx[48:]) and torch.equal(y[:24],rawy[:24]);target=teacher[[lookups['old'][row,1] for row in draw['anchors']]];opt.zero_grad(set_to_none=True);loss=m.objective(model,x,y,target);assert float(loss.detach())==run['losses'][step];loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();updates+=1
  final=run['checkpoints'][-1];assert prev.sha(Path(final['delta']))==final['delta_sha256'] and prev.sha(Path(final['optimizer']))==final['optimizer_sha256'];delta=prev.load_file(final['delta']);assert all(torch.equal(model.state_dict()[k],v) for k,v in delta.items());saved=torch.load(final['optimizer'],map_location='cpu',weights_only=True)
  for pid,items in opt.state_dict()['state'].items():
   for key,value in items.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['step']==saved['next_draw_index']==1000 and saved['losses']==run['losses'];assert s.evaluate(model.projection('p'),data)==run['source'];assert [n for n,v in model.named_parameters() if not torch.equal(v,obj['model_state'][n])]==run['changed_parameter_keys'];torch.set_num_threads(1)
  with torch.inference_mode():
   for case in chosen:actual=generate(model,case,core);assert actual==next(x for x in run['native'] if x['name']==case['name']);regenerated+=len(actual['pairs'])
  for row in run['native']:
   assert row['flags']==flags([q['on']['pitch'] for q in row['pairs']]);assert len(row['pairs'])==24 if not row['error'] else len(row['pairs'])<24 and row['rejected_pair']['off']['time']<=0
   if row['error']:rejected+=1
   for pair in row['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']==row['known_velocity_from_observed_prefix'] and pair['off']['vel']==0 and pair['off']['time']>0;accepted+=1
  gate=g.acceptance(run,r);c=next(x for x in control['results'] if x['arm']=='repeat_rehearsal' and x['seed']==run['seed'])
  for suite in ('primary80','short30'):
   for key in ('same8','alternating8'):
    if sum(x['flags'][key] for x in run['native'] if x['suite']==suite)>sum(x['flags'][key] for x in c['native'] if x['suite']==suite):gate['failures'].append(suite+'/'+key+'/vs_control')
  gate['passes_all']=not gate['failures'];gates.append(gate);dest=ROOT/'training/research-archives/transposition-v322';dest.mkdir(exist_ok=True);archive=dest/f"seed-{run['seed']}-head-and-optimizer.tar.gz"
  with tarfile.open(archive,'w:gz') as tar:tar.add(final['delta'],arcname='delta.safetensors');tar.add(final['optimizer'],arcname='optimizer.pt')
  with tarfile.open(archive) as tar:
   for member,key in [('delta.safetensors','delta_sha256'),('optimizer.pt','optimizer_sha256')]:assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==final[key]
  (dest/f"seed-{run['seed']}-manifest.json").write_text(json.dumps(dict(seed=run['seed'],archive=archive.name,archive_sha256=prev.sha(archive),checkpoint=final,scope='Finalhead+optimizer/resumestateonly;parent/featuresexternal.Notcompleteworkspacebackup.'),indent=2)+'\n');print('VERIFIED',run['seed'],flush=True)
 out=dict(complete=True,new_candidate_updates=2000,all_updates_replayed=updates,all3052_transposition_labels_and_rhythm_intervals_checked=True,native_feature_checks=nativefeaturechecks,max_native_feature_error=maxerror,common_and_anchors_unchanged_each_update=True,accepted_pairs_structurally_checked=accepted,rejected_raw_pairs_preserved=rejected,selected_pairs_regenerated=regenerated,other_native_pairs_not_independently_regenerated=True,acceptance=gates,both_seeds_pass=all(g['passes_all'] for g in gates),installed=False,musicality_verified=False)
 (ROOT/'training/reports/transposition-v322-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
