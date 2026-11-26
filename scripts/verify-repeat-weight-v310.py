"""Independent final-quarter resume, source/native recheck, and fixed acceptance."""
import hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-repeat-weight-v310.py');study=importlib.util.module_from_spec(sp);sp.loader.exec_module(study);prev=study.prev
from training.studio_task_learning import flags

def checks(run,parent,control):
 failures=[];changes={}
 for domain in ('vocal','instrumental'):
  changes[domain]={}
  for length in ('1','2','16'):
   s=run['source']['native128'][domain][length];p=parent['parent_source']['native128'][domain][length];c=control['source']['native128'][domain][length];changes[domain][length]=dict(correct=s['correct'],parent_correct=p['correct'],control_correct=c['correct'],mean_nll=s['mean_nll'],parent_mean_nll=p['mean_nll'])
   if s['correct']<p['correct']:failures.append(f'{domain}/L{length}/correct')
   if s['mean_nll']>p['mean_nll']+1e-7:failures.append(f'{domain}/L{length}/NLL')
   for key,value in s['teacher_auxiliary_nll'].items():
    if value>p['teacher_auxiliary_nll'][key]+1e-7:failures.append(f'{domain}/L{length}/{key}')
 s=run['source']['native128']['vocal']['16'];p=parent['parent_source']['native128']['vocal']['16']
 for a,b in zip(s['source_fullhistory_cohorts'],p['source_fullhistory_cohorts']):
  assert a['kind']==b['kind'] and a['n']==b['n']
  if a['correct']<b['correct']:failures.append('vocal/L16/cohort/'+a['kind'])
 suites={}
 for suite in ('primary80','short30'):
  def totals(records):return {k:sum(x['flags'][k] for x in records if x['suite']==suite) for k in ('same8','alternating8')}
  a=totals(run['native']);b=totals(parent['parent_native']);c=totals(control['native']);suites[suite]=dict(candidate=a,parent=b,control=c)
  for k in a:
   if a[k]>b[k]:failures.append(suite+'/'+k+'/vs_parent')
   if a[k]>c[k]:failures.append(suite+'/'+k+'/vs_control')
 if any(x['error'] or len(x['pairs'])!=24 for x in run['native']):failures.append('incomplete native trajectory')
 descriptive_same4={suite:{label:sum(x['flags']['same4'] for x in records if x['suite']==suite) for label,records in [('candidate',run['native']),('parent',parent['parent_native']),('control',control['native'])]} for suite in ('primary80','short30')}
 return dict(seed=run['seed'],passes_all_predeclared_checks=not failures,failures=failures,source_comparison=changes,native_comparison=suites,descriptive_same4=descriptive_same4)

def main():
 sources,data,old,draws,obj,core,teachers=study.setup();pp=ROOT/'training/reports/repeat-weight-v310-protocol.json';protocol=json.loads(pp.read_text());assert prev.sha(ROOT/'scripts/train-repeat-weight-v310.py')==protocol['implementation_sha256'];assert prev.sha(ROOT/'training/notochord_packed_context.py')==protocol['helper_sha256'];assert prev.sha(ROOT/'training/reports/retention-v309-training.json')==protocol['control_sha256'];assert old['feature_sha256']==protocol['old_feature_sha256'];assert {k:prev.sha(p) for k,p in sources.paths.items()}==protocol['sources_sha256'];preflight=study.validate_weights(sources,draws);assert preflight==json.loads((ROOT/'training/reports/repeat-weight-v310-preflight.json').read_text())['weight_preflight'];r=json.loads((ROOT/'training/reports/repeat-weight-v310-training.json').read_text());oldreport=json.loads((ROOT/'training/reports/retention-v309-training.json').read_text());cases,_=prev.prior.cases_and_parent();names=['legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17'];chosen=[c for c in cases if c['name'] in names];assert len(chosen)==4;verified=[];gates=[];totalpairs=0
 for run in r['results']:
  torch.set_num_threads(4);m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();opt,params=prev.set_trainable(m,'context_replay');saved=prev.restore(m,opt,next(c for c in run['checkpoints'] if c['step']==150),prev.sha(pp));assert saved['losses']==run['losses'][:150]
  for step in range(150,200):
   opt.zero_grad(set_to_none=True);loss,parts=study.objective(m,sources,draws[run['seed']][step],teachers);assert float(loss.detach())==run['losses'][step];loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
   if (step+1)%25==0:print('REPLAY',run['seed'],step+1,flush=True)
  final=run['checkpoints'][-1];delta=prev.load_file(final['delta']);assert prev.sha(Path(final['delta']))==final['delta_sha256'] and prev.sha(Path(final['optimizer']))==final['optimizer_sha256'];assert all(torch.equal(m.state_dict()[k],v) for k,v in delta.items());saved=torch.load(final['optimizer'],map_location='cpu',weights_only=True)
  for pid,values in opt.state_dict()['state'].items():
   for key,value in values.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['step']==saved['next_draw_index']==200 and saved['losses']==run['losses'];changed=[n for n,p in m.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert changed==run['changed_parameter_keys'] and set(changed)==set(delta)
  metrics=prev.live_evaluate(m,sources,data)
  for mode,domains in metrics.items():
   for domain,lengths in domains.items():
    for length,metric in lengths.items():
     expected=run['source'][mode][domain][length];assert metric['correct']==expected['correct'] and abs(metric['mean_nll']-expected['mean_nll'])<1e-7 and metric['source_fullhistory_cohorts']==expected['source_fullhistory_cohorts']
     if mode=='native128':
      for key,value in metric['teacher_auxiliary_nll'].items():assert abs(value-expected['teacher_auxiliary_nll'][key])<1e-7
  actual=prev.native(m,chosen,core);assert actual==[x for x in run['native'] if x['name'] in names]
  assert len(run['native'])==110
  for x in run['native']:
   assert x['flags']==flags([p['on']['pitch'] for p in x['pairs']])
   for pair in x['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']>0 and pair['off']['vel']==0 and pair['off']['time']>0;totalpairs+=1
  # Backup final trainable deltas; parent and optimizer are explicitly outside this archive.
  dest=ROOT/'training/research-archives/repeat-weight-v310';dest.mkdir(exist_ok=True);archive=dest/f"seed-{run['seed']}-final-weights.tar.gz"
  with tarfile.open(archive,'w:gz') as t:t.add(final['delta'],arcname='delta.safetensors')
  with tarfile.open(archive,'r:gz') as t:assert hashlib.sha256(t.extractfile('delta.safetensors').read()).hexdigest()==final['delta_sha256']
  manifest=dict(seed=run['seed'],step=200,archive=archive.name,archive_sha256=prev.sha(archive),delta_sha256=final['delta_sha256'],protocol_sha256=prev.sha(pp),scope='Final GRU+pitch weight delta only. Requires pinned original parent. Optimizer and intermediate snapshots remain external; no full workspace backup.')
  (dest/f"seed-{run['seed']}-manifest.json").write_text(json.dumps(manifest,indent=2)+'\n');control=next(x for x in oldreport['results'] if x['arm']=='one_note_retention' and x['seed']==run['seed']);gates.append(checks(run,r,control));verified.append(dict(seed=run['seed'],optimizer_updates_replayed=50,final_weights_and_optimizer_exact=True,source_metrics_recomputed=True,native_trajectories_regenerated=names));print('VERIFIED',run['seed'],flush=True)
 out=dict(complete=True,main_updates=400,independent_replay_updates=100,first_300_main_updates_not_independently_reexecuted=True,structurally_verified_pairs=totalpairs,native_pairs_independently_regenerated=192,results=verified,acceptance=gates,all_predeclared_checks_pass=all(g['passes_all_predeclared_checks'] for g in gates),installed=False,musicality_verified=False)
 (ROOT/'training/reports/repeat-weight-v310-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
