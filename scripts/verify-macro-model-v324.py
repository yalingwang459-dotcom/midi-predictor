"""Full fresh-model training replay; check causality, states and recovery archives."""
import hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('t',ROOT/'scripts/train-macro-notes-v324.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.macro_note_model_v324 import MacroNoteModel,encode_batch,loss_batch,metrics

def main():
 records,vocab,tensors,lookup=t.setup();pp=ROOT/'training/reports/macro-model-v324-protocol.json';p=json.loads(pp.read_text());assert t.sha(ROOT/'scripts/train-macro-notes-v324.py')==p['implementation_sha256'] and t.sha(ROOT/'training/macro_note_model_v324.py')==p['model_sha256'];prep=json.loads((ROOT/'training/reports/macro-notes-v323-preparation.json').read_text());assert t.sha(ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json')==prep['vocabulary_sha256'];tp=ROOT/'training/reports/macro-model-v324-draws.json';assert t.sha(tp)==p['draws_sha256'];draws=json.loads(tp.read_text());r=json.loads((ROOT/'training/reports/macro-model-v324-training.json').read_text());probe_ids=p['probe']['ids']
 for seed,batches in draws.items():
  assert len(batches)==2000
  for ids in batches:
   assert len(ids)==72 and all(records[i]['metadata']['split']=='train' for i in ids)
   for domain in ('old','new'):
    for length in (1,2,3,4,8,16):assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['requested_length']==length for i in ids)==6
 assert all(records[i]['metadata']['split']=='train' for i in probe_ids);results=[];count=0
 for run in r['results']:
  torch.set_num_threads(4);torch.manual_seed(run['seed']);model=MacroNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']));opt=torch.optim.AdamW(model.parameters(),lr=.001 if run['label']=='diagnostic' else .0003)
  for step in range(run['updates']):
   model.train();ids=probe_ids if run['label']=='diagnostic' else draws[str(run['seed'])][step];opt.zero_grad(set_to_none=True);loss=loss_batch(model,tensors,ids);assert float(loss.detach())==run['losses'][step],(run['label'],step);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();count+=1
  cp=run['checkpoints'][-1];assert t.sha(Path(cp['weights']))==cp['weight_sha256'] and t.sha(Path(cp['optimizer']))==cp['optimizer_sha256'];weights=load_file(cp['weights']);assert all(torch.equal(model.state_dict()[k],v) for k,v in weights.items());saved=torch.load(cp['optimizer'],map_location='cpu',weights_only=True)
  for pid,items in opt.state_dict()['state'].items():
   for key,value in items.items():assert torch.equal(value,saved['optimizer']['state'][pid][key]) if isinstance(value,torch.Tensor) else value==saved['optimizer']['state'][pid][key]
  assert saved['step']==run['updates'] and saved['losses']==run['losses'] and torch.equal(saved['rng'],torch.get_rng_state());assert metrics(model,tensors,probe_ids)==run['probe_score']
  if run['label']!='diagnostic':assert t.evaluate(model,records,tensors)==run['development']
  model.eval();ids=probe_ids[:8];y=tensors['y'][ids];h=encode_batch(model,tensors,ids);a=model.heads(h,y[:,0],y[:,1])[0];b=model.heads(h,(y[:,0]+11)%128,(y[:,1]+1)%len(vocab['duration_quarters']))[0];assert torch.equal(a,b)
  duration,wait=model.heads(h,y[:,0],y[:,1])[1:3];grads=torch.autograd.grad(duration.sum()+wait.sum(),tuple(model.pitch.parameters()),allow_unused=True);assert all(g is None or not bool(g.any()) for g in grads)
  dest=ROOT/'training/research-archives/macro-model-v324';dest.mkdir(exist_ok=True);archive=dest/(run['label']+'-model-and-optimizer.tar.gz')
  with tarfile.open(archive,'w:gz') as tar:tar.add(cp['weights'],arcname='model.safetensors');tar.add(cp['optimizer'],arcname='optimizer.pt')
  with tarfile.open(archive) as tar:
   for member,key in [('model.safetensors','weight_sha256'),('optimizer.pt','optimizer_sha256')]:assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==cp[key]
  (dest/(run['label']+'-manifest.json')).write_text(json.dumps(dict(label=run['label'],diagnostic_only=run['label']=='diagnostic',archive=archive.name,archive_sha256=t.sha(archive),checkpoint=cp,vocabulary_sha256=prep['vocabulary_sha256'],scope='Fullsmallmodel+optimizer/RNG. Dataset/vocabinGit;intermediatesexternal.NoNotochordweightsrequired.NotStudioinstaller.'),indent=2)+'\n');results.append(dict(label=run['label'],all_updates_replayed_exactly=True,final_weights_optimizer_rng_exact=True,source_metrics_recomputed=True,pitch_future_label_invariance=True,temporal_teacher_loss_no_direct_pitch_readout_gradient=True));print('VERIFIED',run['label'],flush=True)
 out=dict(complete=True,actual_candidate_updates=4000,actual_diagnostic_updates=1000,all_training_updates_independently_reexecuted=count,TRAIN_only_draws_verified=True,results=results,installed=False,musicality_verified=False)
 (ROOT/'training/reports/macro-model-v324-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
