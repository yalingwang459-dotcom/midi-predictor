"""Replay all400headupdates, verify source/native and archive final resume states."""
import hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-noteon-task-v317.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev
from training.notochord_noteon_task_v317 import generate
from training.studio_task_learning import flags

def acceptance(run,report):
 failures=[]
 for domain in ('vocal','instrumental'):
  for length in ('1','2','16'):
   a=run['source']['native128'][domain][length];b=report['parent_source']['native128'][domain][length]
   if a['correct']<b['correct']:failures.append(f'{domain}/L{length}/correct')
   if a['mean_nll']>b['mean_nll']+1e-7:failures.append(f'{domain}/L{length}/NLL')
 a=run['source']['native128']['vocal']['16'];b=report['parent_source']['native128']['vocal']['16']
 for x,y in zip(a['source_fullhistory_cohorts'],b['source_fullhistory_cohorts']):
  assert x['kind']==y['kind'] and x['n']==y['n']
  if x['correct']<y['correct']:failures.append('vocal/L16/'+x['kind'])
 native={}
 for suite in ('primary80','short30'):
  def counts(rows):return {k:sum(x['flags'][k] for x in rows if x['suite']==suite) for k in ('same4','same8','alternating8')}
  a=counts(run['native']);b=counts(report['parent_native']);native[suite]=dict(candidate=a,parent=b)
  for key in ('same8','alternating8'):
   if a[key]>b[key]:failures.append(suite+'/'+key)
 incomplete=sum(bool(x['error']) or len(x['pairs'])!=24 for x in run['native'])
 if incomplete:failures.append('incomplete_native_trajectories')
 return dict(seed=run['seed'],passes_all=not failures,failures=failures,native=native,incomplete_trajectories=incomplete)

def main():
 sources,data,old,draws,obj,core=s.load();torch.set_num_threads(4);pp=ROOT/'training/reports/noteon-task-v317-protocol.json';p=json.loads(pp.read_text());assert prev.sha(ROOT/'scripts/train-noteon-task-v317.py')==p['implementation_sha256'] and prev.sha(ROOT/'training/notochord_noteon_task_v317.py')==p['helper_sha256'] and prev.sha(ROOT/'training/notochord_noteon_task.py')==p['feature_helper_sha256'];assert prev.sha(ROOT/'training/reports/noteon-task-v316-preflight.json')==p['preflight_sha256'];r=json.loads((ROOT/'training/reports/noteon-task-v317-training.json').read_text());nl={(v['row'],v['requested_length']):i for i,v in enumerate(data['instrumental']['records'])};ol={(v['row'],v['requested_length']):i for i,v in enumerate(old['records'])};parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval()
 with torch.inference_mode():teacher_old=parent.projection('p')(old['features'])[:,:128].log_softmax(-1).clone()
 teacher_old=teacher_old.clone();assert s.evaluate(parent.projection('p'),data)==r['parent_source'];cases,_=prev.prior.cases_and_parent();chosen=[c for c in cases if c['name'] in ('legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17')];total=0;regenerated=0;gates=[]
 for run in r['results']:
  torch.set_num_threads(4);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control');head=model.projection('p')
  for step,draw in enumerate(draws[run['seed']]):
   x,y,anchor=s.batch(draw,data,old,nl,ol);tid=[ol[row,l] for row,l in zip(draw['other'],draw['length_other']) if l==1];opt.zero_grad(set_to_none=True);loss,part=s.objective(head,x,y,anchor,teacher_old[tid]);assert float(loss.detach())==run['losses'][step];loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
  final=run['checkpoints'][-1];assert prev.sha(Path(final['delta']))==final['delta_sha256'] and prev.sha(Path(final['optimizer']))==final['optimizer_sha256'];delta=prev.load_file(final['delta']);assert all(torch.equal(model.state_dict()[k],v) for k,v in delta.items());saved=torch.load(final['optimizer'],map_location='cpu',weights_only=True)
  for pid,items in opt.state_dict()['state'].items():
   for key,value in items.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['step']==saved['next_draw_index']==200 and saved['losses']==run['losses'];assert [n for n,p in model.named_parameters() if not torch.equal(p,obj['model_state'][n])]==run['changed_parameter_keys'];assert s.evaluate(head,data)==run['source']
  torch.set_num_threads(1)
  with torch.inference_mode():
   for c in chosen:assert generate(model,c,core)==next(x for x in run['native'] if x['name']==c['name']);regenerated+=24
  assert len(run['native'])==110
  for row in run['native']:
   assert (len(row['pairs'])==24 if row['error'] is None else len(row['pairs'])<24 and row['rejected_pair']['off']['time']<=0) and row['flags']==flags([q['on']['pitch'] for q in row['pairs']])
   for pair in row['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']==row['known_velocity_from_observed_prefix'] and pair['off']['vel']==0 and pair['off']['time']>0;total+=1
  dest=ROOT/'training/research-archives/noteon-task-v317';dest.mkdir(exist_ok=True);archive=dest/f"seed-{run['seed']}-head-and-optimizer.tar.gz"
  with tarfile.open(archive,'w:gz') as t:t.add(final['delta'],arcname='delta.safetensors');t.add(final['optimizer'],arcname='optimizer.pt')
  with tarfile.open(archive) as t:
   for member,key in [('delta.safetensors','delta_sha256'),('optimizer.pt','optimizer_sha256')]:assert hashlib.sha256(t.extractfile(member).read()).hexdigest()==final[key]
  manifest=dict(seed=run['seed'],step=200,archive=archive.name,archive_sha256=prev.sha(archive),delta_sha256=final['delta_sha256'],optimizer_sha256=final['optimizer_sha256'],protocol_sha256=prev.sha(pp),scope='Final pitch-head delta+optimizer/RNG/traceindex. Originalparent and featurecaches remain external; notfullworkspacebackup. Strictmergefullparameterkeysintooriginalparent.')
  (dest/f"seed-{run['seed']}-manifest.json").write_text(json.dumps(manifest,indent=2)+'\n');gates.append(acceptance(run,r));print('VERIFIED',run['seed'],flush=True)
 torch.set_num_threads(1)
 with torch.inference_mode():
  for c in chosen:assert generate(parent,c,core)==next(x for x in r['parent_native'] if x['name']==c['name']);regenerated+=24
 out=dict(complete=True,main_optimizer_updates=400,all400_updates_replayed_exactly=True,parent_and_candidate_source_scores_recomputed=True,candidate_pairs_structurally_checked=total,selected_parent_and_candidate_pairs_regenerated=regenerated,acceptance=gates,passes_all=all(x['passes_all'] for x in gates),installed=False,musicality_verified=False)
 (ROOT/'training/reports/noteon-task-v317-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
