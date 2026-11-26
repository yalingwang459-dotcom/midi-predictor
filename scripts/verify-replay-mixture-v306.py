"""Independent replay of schedules/updates and checks of TRAIN-only mixture."""
import contextlib,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
from collections import Counter
import torch,numpy as np
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-replay-mixture-v306.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.studio_task_learning import flags
class IndependentStream:
 def __init__(self,pool,seed):self.pool=list(pool);self.rng=random.Random(seed);self.order=[];self.cursor=0;self.epochs=0
 def next(self,n):
  out=[]
  for _ in range(n):
   if self.cursor==len(self.order):self.order=self.pool.copy();self.rng.shuffle(self.order);self.cursor=0
   out.append(self.order[self.cursor]);self.cursor+=1
   if self.cursor==len(self.order):self.epochs+=1
  return out
 def check(self,state):assert state['pool']==self.pool and state['order']==self.order and state['cursor']==self.cursor and state['epochs']==self.epochs and state['rng']==self.rng.getstate()

def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/replay-mixture-v306-training.json').read_text());protocol=json.loads((ROOT/'training/reports/replay-mixture-v306-protocol.json').read_text());data,old=study.load_all();new=data['instrumental'];npool=protocol['train_new_ids'];opool=protocol['train_old_ids'];nl={(d['row'],d['requested_length']):i for i,d in enumerate(new['records'])};ol={(d['row'],d['requested_length']):i for i,d in enumerate(old['records'])};assert len(npool)==4541 and len(opool)==4774;assert set(opool).isdisjoint({d['row'] for d in data['vocal']['records']});assert all(d['split']=='train' for d in old['records']);obj,_=study.previous.prior.loader.safe_checkpoint();core=study.previous.prior.loader.core_module();cache=Path('/workspace/pretrained-model-cache/notochord-v282');cases={c['name']:c for c in json.loads((ROOT/'training/reports/replay-mixture-v306-native-protocol.json').read_text())};cons=core.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);updates=0;pairs=0;regenerated=0;summaries=[]
 for run in r['results']:
  m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();head=m.projection('p');opt=torch.optim.AdamW(head.parameters(),lr=1e-4);seed=run['seed'];streams=dict(common=IndependentStream(npool,seed),extra=IndependentStream(npool,seed+306000),replay=IndependentStream(opool,seed+306100),length_common=IndependentStream([1,2,3,4,8,16],seed+306200),length_other=IndependentStream([1,2,3,4,8,16],seed+306201))
  for expected,d in zip(run['losses'],run['row_draws']):
   ids=streams['common'].next(24);other=streams['extra' if run['arm']=='new_only' else 'replay'].next(24);ls=streams['length_common'].next(24);lo=streams['length_other'].next(24);assert ids==d['common_new'] and other==d['other'] and ls==d['length_common'] and lo==d['length_other'];assert Counter(ls)=={l:4 for l in [1,2,3,4,8,16]} and Counter(lo)=={l:4 for l in [1,2,3,4,8,16]};nx=[nl[i,l] for i,l in zip(ids,ls)];second=new if run['arm']=='new_only' else old;lookup=nl if run['arm']=='new_only' else ol;ox=[lookup[i,l] for i,l in zip(other,lo)];opt.zero_grad(set_to_none=True);x=torch.cat([new['features'][nx],second['features'][ox]]);y=torch.cat([new['targets'][nx],second['targets'][ox]]);loss=torch.nn.functional.cross_entropy(head(x),y);assert float(loss.detach())==expected;loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();updates+=1
  hp=cache/f"v306-{run['arm']}-{seed}-head.safetensors";assert hashlib.sha256(hp.read_bytes()).hexdigest()==run['head_sha256'];state=load_file(str(hp));assert all(torch.equal(v,state[k]) for k,v in head.state_dict().items());op=cache/f"v306-{run['arm']}-{seed}-optimizer.pt";assert hashlib.sha256(op.read_bytes()).hexdigest()==run['optimizer_sha256'];saved=torch.load(op,map_location='cpu',weights_only=True);assert saved['updates']==200
  for key,stream in streams.items():stream.check(saved[key])
  for pid,values in opt.state_dict()['state'].items():
   for k,v in values.items():assert torch.equal(v,saved['optimizer']['state'][pid][k]) if isinstance(v,torch.Tensor) else v==saved['optimizer']['state'][pid][k]
  with torch.inference_mode():
   for domain,dd in data.items():
    lp=head(dd['features']).log_softmax(-1);pred=lp.argmax(-1)
    for length,metric in run['source'][domain].items():
     ids=[i for i,rec in enumerate(dd['records']) if rec['requested_length']==int(length) and (domain=='vocal' or rec['split']=='development_Rieding')];assert int((pred[ids]==dd['targets'][ids]).sum())==metric['correct'];assert abs(float(-lp[ids,dd['targets'][ids]].mean())-metric['mean_nll'])<1e-7
     for cohort in metric['source_fullhistory_cohorts']:
      selected=[i for i in ids if dd['records'][i]['kind']==cohort['kind']];assert int((pred[selected]==dd['targets'][selected]).sum())==cohort['correct']
  for d in run['native']:
   assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
   for p in d['pairs']:assert p['on']['inst']==p['off']['inst']==1 and p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0 and p['off']['time']>0;pairs+=1
   if run['arm']=='old_replay' and d['name'] in ('legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17'):
    c=cases[d['name']]
    with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
     m.reset()
     for e in c['events']:m.feed(**e)
     torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
     for p in d['pairs']:
      on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on==p['on'] and off==p['off'];regenerated+=1
  common_ids=[i for d in run['row_draws'] for i in d['common_new']];other_ids=[i for d in run['row_draws'] for i in d['other']];summaries.append(dict(arm=run['arm'],seed=seed,common_new_unique=len(set(common_ids)),other_unique=len(set(other_ids)),common_new_complete_epochs=streams['common'].epochs,other_complete_epochs=streams['extra' if run['arm']=='new_only' else 'replay'].epochs))
 for seed in (17,29):
  a=next(d for d in r['results'] if d['arm']=='new_only' and d['seed']==seed);b=next(d for d in r['results'] if d['arm']=='old_replay' and d['seed']==seed)
  for x,y in zip(a['row_draws'],b['row_draws']):assert x['common_new']==y['common_new'] and x['length_common']==y['length_common'] and x['length_other']==y['length_other']
 assert updates==800;out=dict(complete=True,optimizer_updates_exact_replayed=800,TRAIN_replay_excludes_development=True,common_new_rows_and_length_schedules_matched=True,optimizer_and_all_stream_resume_states_verified=True,source_metrics_recomputed=True,native_pairs_structurally_verified=pairs,selected_replay_native_pairs_exactly_regenerated=regenerated,coverage=summaries,promotion=False,scope='Equal totalquerybudget, replayhas halfnewexposure;not isolatedsame-new-exposuregain. CachesexternalnotGit-backed, no musicality/final/rights clearance.')
 (ROOT/'training/reports/replay-mixture-v306-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
