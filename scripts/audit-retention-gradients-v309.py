"""TRAIN-only local gradient comparison; zero optimizer updates, no model selection."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-retention-v309.py');study=importlib.util.module_from_spec(sp);sp.loader.exec_module(study);prev=study.prev
from training.notochord_packed_context import pitch_logits

def main():
 sources,data,old,draws,obj,core,teachers=study.setup();oldrecords=[r for r in old['records'] if r['requested_length']==16];newrecords=[r for r in data['instrumental']['records'] if r['requested_length']==16 and r['split']=='train_Torinesi'];oldids=sorted({r['row'] for r in oldrecords});anchors=[oldids[(i*(len(oldids)-1))//47] for i in range(48)];exits={d:[r['row'] for r in records if r['kind']=='repeat_exit'] for d,records in [('old',oldrecords),('new',newrecords)]};assert len(set(anchors))==48 and len(exits['old'])==173 and len(exits['new'])==55
 protocol=dict(optimizer_updates=0,anchor_selection='48 evenly spaced ordinal oldTRAIN positions, each length1, frozen before gradient outcomes',anchors=anchors,exit_rows=exits,exit_context_length=16,losses='Retention KL(parent||student) native128 on48anchors vs mean pitchCE129 on all173oldTRAIN/55newTRAIN repeat exits separately. No auxiliary objective included in this diagnostic.',models='Fixed final200 v308 context and v309 retention seeds17/29. No update, coefficient selection, model promotion or development gradient.',interpretation='Local cosine and derivative only, not a causal explanation of the full training trajectory. Small anchor sample and omission of joint auxiliary/background loss limit interpretation.',helper_sha256=prev.sha(ROOT/'training/notochord_packed_context.py'),implementation_sha256=prev.sha(Path(__file__)))
 pp=ROOT/'training/reports/retention-v309-gradient-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[]
 for label,file in [('control','context-replay-v308-training.json'),('retention','retention-v309-training.json')]:
  report=json.loads((ROOT/'training/reports'/file).read_text())
  for run in report['results']:
   if label=='control' and run['arm']!='context_replay':continue
   model=core.Notochord(**obj['kw']['model']);state=dict(obj['model_state']);cp=run['checkpoints'][-1];assert prev.sha(Path(cp['delta']))==cp['delta_sha256'];state.update(prev.load_file(cp['delta']));model.load_state_dict(state,strict=True);model.eval();opt,params=prev.set_trainable(model,'context_replay');named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];opt.zero_grad(set_to_none=True)
   ev,_,_=sources.batch([('old',i,1) for i in anchors]);logits=pitch_logits(model,ev)[:,:128].log_softmax(-1);target=torch.stack([teachers[i] for i in anchors]);kl=(target.exp()*(target-logits)).sum(-1).mean();kl.backward();anchor_grads={n:p.grad.detach().clone() for n,p in named};metrics={}
   for domain,ids in exits.items():
    opt.zero_grad(set_to_none=True);mean_ce=0.
    for start in range(0,len(ids),48):
     chunk=ids[start:start+48];ev,on,_=sources.batch([(domain,i,16) for i in chunk]);logits=pitch_logits(model,ev);targets=torch.tensor([e['pitch'] for e in on]);loss=torch.nn.functional.cross_entropy(logits,targets,reduction='sum')/len(ids);mean_ce+=float(loss.detach());loss.backward()
    groups={}
    for group,prefix in [('rnn','rnn.'),('pitch_head','projections.1.'),('all','')]:
     dot=0.;a=0.;b=0.
     for name,p in named:
      if name.startswith(prefix):
       x=anchor_grads[name].double();y=p.grad.detach().double();dot+=float((x*y).sum());a+=float(x.square().sum());b+=float(y.square().sum())
     groups[group]=dict(retention_gradient_norm=a**.5,exit_gradient_norm=b**.5,dot=dot,cosine=dot/(a*b)**.5 if a*b>1e-24 else None,exit_loss_first_order_change_per_unit_retention_descent=-dot)
    metrics[domain]=dict(n=len(ids),mean_exit_pitch_ce=mean_ce,gradient_groups=groups)
   # No optimizer.step anywhere; parameters must equal the loaded fixed checkpoint.
   assert all(torch.equal(model.state_dict()[n],v) for n,v in prev.load_file(cp['delta']).items());results.append(dict(model=label,seed=run['seed'],delta_sha256=cp['delta_sha256'],anchor_kl=float(kl.detach()),exits=metrics,parameters_unchanged=True));print('AUDITED',label,run['seed'],flush=True)
 out=dict(complete=True,optimizer_updates=0,protocol_sha256=prev.sha(pp),results=results,installed=False)
 (ROOT/'training/reports/retention-v309-gradient-audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
