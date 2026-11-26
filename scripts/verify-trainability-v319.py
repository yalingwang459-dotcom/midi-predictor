"""Reexecute all3000 diagnostic updates; never use development or generate MIDI."""
import hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('probe',ROOT/'scripts/probe-trainability-v319.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p);prev=p.prev

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);obj,core,selected,anchors,x,y=p.setup();pp=ROOT/'training/reports/trainability-v319-protocol.json';protocol=json.loads(pp.read_text());assert prev.sha(ROOT/'scripts/probe-trainability-v319.py')==protocol['implementation_sha256'];assert selected==protocol['selection'] and anchors==protocol['anchor_feature_indices'];assert len({e['input_sha256'] for e in selected})==len({e['feature_sha256'] for e in selected})==96
 r=json.loads((ROOT/'training/reports/trainability-v319-probe.json').read_text());parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval()
 with torch.inference_mode():teacher=parent.projection('p')(x[96:])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();results=[];count=0
 for run in r['results']:
  arm=run['arm'];model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control');opt.param_groups[0]['lr']=arm['lr'];assert p.metrics(model,x,y,teacher,selected)=={k:v for k,v in run['curve'][0].items() if k!='step'}
  for step in range(1000):
   opt.zero_grad(set_to_none=True);loss=p.objective(model,x,y,teacher,arm['kl']);assert float(loss.detach())==run['losses'][step];loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();count+=1
   if (step+1)%100==0:assert p.metrics(model,x,y,teacher,selected)=={k:v for k,v in run['curve'][(step+1)//100].items() if k!='step'}
  final=run['checkpoints'][-1];delta=prev.load_file(final['delta']);assert prev.sha(Path(final['delta']))==final['delta_sha256'] and prev.sha(Path(final['optimizer']))==final['optimizer_sha256'];assert all(torch.equal(model.state_dict()[k],v) for k,v in delta.items());saved=torch.load(final['optimizer'],map_location='cpu',weights_only=True)
  for pid,items in opt.state_dict()['state'].items():
   for key,value in items.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['step']==saved['next_draw_index']==1000 and saved['losses']==run['losses'];assert [n for n,v in model.named_parameters() if not torch.equal(v,obj['model_state'][n])]==run['changed_parameter_keys']
  with torch.inference_mode():anchor_agreement=int((model.projection('p')(x[96:])[:,:128].argmax(-1)==teacher.argmax(-1)).sum())
  dest=ROOT/'training/research-archives/trainability-v319';dest.mkdir(exist_ok=True);archive=dest/(arm['name']+'-diagnostic-only.tar.gz')
  with tarfile.open(archive,'w:gz') as t:t.add(final['delta'],arcname='delta.safetensors');t.add(final['optimizer'],arcname='optimizer.pt')
  with tarfile.open(archive) as t:
   for member,key in [('delta.safetensors','delta_sha256'),('optimizer.pt','optimizer_sha256')]:assert hashlib.sha256(t.extractfile(member).read()).hexdigest()==final[key]
  manifest=dict(diagnostic_only=True,deploy=False,archive=archive.name,archive_sha256=prev.sha(archive),checkpoint=final,scope='Memorizationprobehead+optimizeronly;parent/featuresexternal.NotaStudio/candidateweight.')
  (dest/(arm['name']+'-manifest.json')).write_text(json.dumps(manifest,indent=2)+'\n');results.append(dict(arm=arm['name'],all1000_updates_exact=True,final_weights_and_optimizer_exact=True,old1_anchor_top1_agreement=anchor_agreement,anchor_n=48));print('VERIFIED',arm['name'],flush=True)
 out=dict(complete=True,main_candidate_updates=0,diagnostic_updates=3000,verification_updates_reexecuted=count,development_queries=0,native_sampled_notes=0,results=results,installed=False,musicality_verified=False)
 (ROOT/'training/reports/trainability-v319-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
