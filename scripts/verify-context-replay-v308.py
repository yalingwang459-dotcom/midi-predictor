"""Control full replay; recurrent final-half exact optimizer resume verification."""
import copy,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-context-replay-v308.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.notochord_packed_context import teacher_components
from training.studio_task_learning import flags

def main():
 torch.use_deterministic_algorithms(True);pp=ROOT/'training/reports/context-replay-v308-protocol.json';p=json.loads(pp.read_text());assert study.sha(ROOT/'training/notochord_packed_context.py')==p['helper_sha256'];r=json.loads((ROOT/'training/reports/context-replay-v308-training.json').read_text());sources=study.Sources();data,old=study.prior.load_all();new=data['instrumental'];nl={(x['row'],x['requested_length']):i for i,x in enumerate(new['records'])};ol={(x['row'],x['requested_length']):i for i,x in enumerate(old['records'])};trace=json.loads((ROOT/'training/reports/replay-mixture-v306-training.json').read_text());draws={seed:next(x for x in trace['results'] if x['arm']=='old_replay' and x['seed']==seed)['row_draws'] for seed in (17,29)};obj,_=study.prior.previous.prior.loader.safe_checkpoint();core=study.prior.previous.prior.loader.core_module();count=0;native_pairs=0;results=[]
 for run in r['results']:
  arm=run['arm'];seed=run['seed'];torch.set_num_threads(p['training_threads']);m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();opt,params=study.set_trainable(m,arm);start=0
  if arm=='context_replay':
   midpoint=next(c for c in run['checkpoints'] if c['step']==100);saved=study.restore(m,opt,midpoint,study.sha(pp));assert saved['losses']==run['losses'][:100];start=100
  for step in range(start,200):
   draw=draws[seed][step];specs=sources.training_specs(draw);target=torch.tensor([sources.rows[d][i]['events'][sources.rows[d][i]['target_event_index']]['pitch'] for d,i,l in specs]);opt.zero_grad(set_to_none=True)
   if arm=='head_control':
    x=torch.stack([(new if d=='new' else old)['features'][(nl if d=='new' else ol)[i,l]] for d,i,l in specs]);loss=torch.nn.functional.cross_entropy(m.projection('p')(x),target)
   else:
    ev,ons,offs=sources.batch(specs);c=teacher_components(m,ev,ons,offs);loss=torch.nn.functional.cross_entropy(c['logits'],target)+.1*sum(c[k].mean() for k in ('velocity_nll','onset_nll','duration_nll'))
   assert float(loss.detach())==run['losses'][step],(arm,seed,step,float(loss.detach()),run['losses'][step]);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();count+=1
   if (step+1)%25==0:print('REPLAY',arm,seed,step+1,flush=True)
  final=next(c for c in run['checkpoints'] if c['step']==200);assert study.sha(Path(final['delta']))==final['delta_sha256'] and study.sha(Path(final['optimizer']))==final['optimizer_sha256'];delta=load_file(final['delta']);assert all(torch.equal(m.state_dict()[k],v) for k,v in delta.items());saved=torch.load(final['optimizer'],map_location='cpu',weights_only=True);actual=opt.state_dict()
  for pid,values in actual['state'].items():
   for key,value in values.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['next_draw_index']==200 and saved['losses']==run['losses']
  if arm=='context_replay':
   evaluated=study.live_evaluate(m,sources,data)
   for mode,domains in evaluated.items():
    for domain,lengths in domains.items():
     for length,metric in lengths.items():
      expected=run['source'][mode][domain][length];assert metric['correct']==expected['correct'] and abs(metric['mean_nll']-expected['mean_nll'])<1e-7
      if mode=='native128':
       for k,v in metric['teacher_auxiliary_nll'].items():assert abs(v-expected['teacher_auxiliary_nll'][k])<1e-7
  else:
   evaluated=study.cached_evaluate(m.projection('p'),data,r['parent_source']);assert evaluated==run['source']
  assert len(run['native'])==110
  for d in run['native']:
   assert flags([v['on']['pitch'] for v in d['pairs']])==d['flags']
   for pair in d['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']>0 and pair['off']['vel']==0 and pair['off']['time']>0;native_pairs+=1
  changed=[n for n,param in m.named_parameters() if not torch.equal(param,obj['model_state'][n])];assert changed==run['changed_parameter_keys'];assert all(n.startswith('projections.1.') or (arm=='context_replay' and n.startswith('rnn.')) for n in changed);results.append(dict(arm=arm,seed=seed,replayed_updates=200-start,verified_final_weights=True,verified_optimizer_buffers=True,source_metrics_recomputed=True))
 assert count==600;out=dict(complete=True,total_actual_main_updates=800,independent_optimizer_updates_replayed=600,head_control_updates_replayed=400,context_final_half_updates_replayed=200,context_first_half_updates_not_independently_reexecuted=200,model_deltas_and_optimizer_resume_exact=True,source_pitch_and_teacher_aux_metrics_recomputed=True,trained_native_pairs_structurally_verified=native_pairs,native_generation_independently_reexecuted=False,results=results,promotion=False,scope='Fixedfinal200; context verification resumesstep100. No duplicatedtrainingcount, finalmusicity/latency/rights guarantee.')
 (ROOT/'training/reports/context-replay-v308-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
