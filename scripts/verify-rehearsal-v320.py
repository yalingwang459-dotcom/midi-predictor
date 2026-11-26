"""Exact4000update replay, source/native checks, fixed acceptance and backup."""
import hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-rehearsal-v320.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);s=m.s;prev=m.prev
from training.notochord_noteon_task_v317 import generate
from training.studio_task_learning import flags
sp=importlib.util.spec_from_file_location('gate',ROOT/'scripts/verify-noteon-task-v317.py');gate=importlib.util.module_from_spec(sp);sp.loader.exec_module(gate)

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);sources,data,old,obj,core,datasets,lookups,pools=m.setup();pp=ROOT/'training/reports/rehearsal-v320-protocol.json';p=json.loads(pp.read_text());assert prev.sha(ROOT/'scripts/train-rehearsal-v320.py')==p['implementation_sha256'] and prev.sha(ROOT/'training/notochord_noteon_task_v317.py')==p['helper_sha256'];assert pools==p['source_pools'];tp=ROOT/'training/reports/rehearsal-v320-draws.json';assert prev.sha(tp)==p['draws_sha256'];draws=json.loads(tp.read_text());r=json.loads((ROOT/'training/reports/rehearsal-v320-training.json').read_text());parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval()
 with torch.inference_mode():teacher=parent.projection('p')(old['features'])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();assert s.evaluate(parent.projection('p'),data)==r['parent_source'];cases,_=prev.prior.cases_and_parent();chosen=[c for c in cases if c['name'] in ('legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17')];count=0;accepted=0;rejected=0;reexecuted=0;results=[];gates=[]
 # Independently validate all frozen supervision/anchor IDs and visible repeat contexts.
 exposure=[]
 for seed,trace in draws.items():
  for arm in m.ARMS:
   hist={k:0 for k in ('background','repeat_exit','repeat_continue')}
   for draw in trace:
    assert len(draw['common'])==len(draw[arm])==24 and len(draw['anchors'])==48
    for d,row,length in draw['common']+draw[arm]:
     assert row in pools[d]['all'] and (row,length) in lookups[d];kind=sources.rows[d][row]['kind'];hist[kind]+=1
    for row in draw['anchors']:assert row in pools['old']['all']
    if arm=='repeat_rehearsal':
     for d,row,length in draw[arm]:
      source=sources.rows[d][row];assert length==16 and source['kind'] in ('repeat_exit','repeat_continue')
      notes=[e['pitch'] for e in source['events'][:source['target_event_index']] if e['vel']>0];assert len(notes)>=3 and len(set(notes[-3:]))==1;target=source['events'][source['target_event_index']]['pitch'];assert (target==notes[-1])==(source['kind']=='repeat_continue')
   exposure.append(dict(seed=int(seed),arm=arm,supervised_queries=sum(hist.values()),full_source_class_counts=hist,anchor_queries=48000))
 for run in r['results']:
  torch.set_num_threads(4);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control')
  for step,draw in enumerate(draws[str(run['seed'])]):
   x,y=m.batch(draw,run['arm'],datasets,lookups);t=teacher[[lookups['old'][row,1] for row in draw['anchors']]];opt.zero_grad(set_to_none=True);loss=m.objective(model,x,y,t);assert float(loss.detach())==run['losses'][step];loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();count+=1
  final=run['checkpoints'][-1];assert prev.sha(Path(final['delta']))==final['delta_sha256'] and prev.sha(Path(final['optimizer']))==final['optimizer_sha256'];delta=prev.load_file(final['delta']);assert all(torch.equal(model.state_dict()[k],v) for k,v in delta.items());saved=torch.load(final['optimizer'],map_location='cpu',weights_only=True)
  for pid,items in opt.state_dict()['state'].items():
   for key,value in items.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['step']==saved['next_draw_index']==1000 and saved['losses']==run['losses'];assert [n for n,v in model.named_parameters() if not torch.equal(v,obj['model_state'][n])]==run['changed_parameter_keys'];assert s.evaluate(model.projection('p'),data)==run['source'];torch.set_num_threads(1)
  with torch.inference_mode():
   for c in chosen:actual=generate(model,c,core);assert actual==next(x for x in run['native'] if x['name']==c['name']);reexecuted+=len(actual['pairs'])
  assert len(run['native'])==110
  for row in run['native']:
   assert row['flags']==flags([q['on']['pitch'] for q in row['pairs']])
   if row['error']:assert len(row['pairs'])<24 and row['rejected_pair']['off']['time']<=0;rejected+=1
   else:assert len(row['pairs'])==24
   for pair in row['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']==row['known_velocity_from_observed_prefix'] and pair['off']['vel']==0 and pair['off']['time']>0;accepted+=1
  quality=gate.acceptance(run,r)
  if run['arm']=='repeat_rehearsal':
   control=next(x for x in r['results'] if x['arm']=='uniform' and x['seed']==run['seed'])
   for suite in ('primary80','short30'):
    for key in ('same8','alternating8'):
     if sum(x['flags'][key] for x in run['native'] if x['suite']==suite)>sum(x['flags'][key] for x in control['native'] if x['suite']==suite):quality['failures'].append(suite+'/'+key+'/vs_uniform')
   quality['passes_all']=not quality['failures']
  gates.append(dict(arm=run['arm'],**quality));dest=ROOT/'training/research-archives/rehearsal-v320';dest.mkdir(exist_ok=True);archive=dest/f"{run['arm']}-{run['seed']}-head-and-optimizer.tar.gz"
  with tarfile.open(archive,'w:gz') as t:t.add(final['delta'],arcname='delta.safetensors');t.add(final['optimizer'],arcname='optimizer.pt')
  with tarfile.open(archive) as t:
   for member,key in [('delta.safetensors','delta_sha256'),('optimizer.pt','optimizer_sha256')]:assert hashlib.sha256(t.extractfile(member).read()).hexdigest()==final[key]
  (dest/f"{run['arm']}-{run['seed']}-manifest.json").write_text(json.dumps(dict(arm=run['arm'],seed=run['seed'],archive=archive.name,archive_sha256=prev.sha(archive),checkpoint=final,scope='Finalhead+optimizer/resumestate;parent/featuresexternal.Notfullworkspacebackup.'),indent=2)+'\n');results.append(dict(arm=run['arm'],seed=run['seed'],all1000_updates_exact=True,final_weights_and_optimizer_exact=True));print('VERIFIED',run['arm'],run['seed'],flush=True)
 out=dict(complete=True,actual_main_candidate_updates=4000,verification_optimizer_updates_replayed=count,diagnostic_v319_updates_not_included=3000,accepted_native_pairs_checked=accepted,raw_rejected_pairs_preserved=rejected,selected_native_pairs_regenerated=reexecuted,other_native_pairs_not_independently_regenerated=True,exposure=exposure,results=results,acceptance=gates,rehearsal_both_seeds_pass=all(x['passes_all'] for x in gates if x['arm']=='repeat_rehearsal'),installed=False,musicality_verified=False)
 (ROOT/'training/reports/rehearsal-v320-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
