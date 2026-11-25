"""Replay actual context optimizer updates and independently summarize outcomes."""
import contextlib,gzip,importlib.util,io,json,hashlib,sys,random
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-notochord-context-v292.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.studio_task_learning import flags

def summarize(ds):
 out={}
 for kind in ('repeat_continue','repeat_exit','background'):
  x=[d for d in ds if d['kind']==kind];out[kind]=dict(n=len(x),correct=sum(d['predicted']==d['target'] for d in x),mean_nll=sum(d['nll'] for d in x)/len(x),wrong_same=sum(d['predicted']==d['previous'] for d in x) if kind=='repeat_exit' else None)
 return out

def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/notochord-v292-context.json').read_text());protocol=json.loads((ROOT/'training/reports/notochord-v292-protocol.json').read_text());rows=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz').read_bytes()));obj,_=study.loader.safe_checkpoint();source=study.loader.core_module();cache=Path('/workspace/pretrained-model-cache/notochord-v282');total=0;native=0;summary=[]
 for run in r['results']:
  m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
  for name,p in m.named_parameters():p.requires_grad_(name.startswith('projections.1.') or (run['arm']=='context_and_head' and name.startswith('rnn.')))
  params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=1e-5);rng=random.Random(run['seed'])
  for step,(expected,draws) in enumerate(zip(run['losses'],run['row_draws'])):
   generated=[]
   for kind,n in protocol['draws_per_update'].items():generated.extend(rng.choices(protocol['train_row_ids'][kind],k=n))
   assert generated==draws and all(rows[i]['split']=='train' for i in draws);opt.zero_grad(set_to_none=True);logits=study.logits_for(m,[rows[i] for i in draws]);loss=torch.nn.functional.cross_entropy(logits,torch.tensor([rows[i]['source_target_pitch'] for i in draws]));assert float(loss.detach())==expected;loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step();total+=1
   if (step+1)%16==0:print('REPLAY',run['arm'],run['seed'],step+1,flush=True)
  cp=cache/f"v292-{run['arm']}-{run['seed']}.safetensors";assert hashlib.sha256(cp.read_bytes()).hexdigest()==run['checkpoint_sha256'];state=load_file(str(cp));assert set(state)==set(run['changed_keys']);assert all(torch.equal(m.state_dict()[k],v) for k,v in state.items());evaluation=study.evaluate(m,rows,protocol['validation_row_ids']);assert evaluation==run['validation']
  for d in run['native']:
   assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
   for p in d['pairs']:assert p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0;native+=1
  summary.append(dict(arm=run['arm'],seed=run['seed'],source=summarize(evaluation),same8=sum(d['flags']['same8'] for d in run['native']),alternating8=sum(d['flags']['alternating8'] for d in run['native'])))
 for seed in (17,29):assert next(d for d in r['results'] if d['arm']=='head_only' and d['seed']==seed)['row_draws']==next(d for d in r['results'] if d['arm']=='context_and_head' and d['seed']==seed)['row_draws']
 previous={d['row']:d for d in json.loads((ROOT/'training/reports/notochord-v287-source-baseline.json').read_text())['decisions']};assert all(d['predicted']==previous[d['row']]['predicted'] and abs(d['nll']-previous[d['row']]['target_nll'])<1e-5 for d in r['parent_validation'])
 assert total==128
 out=dict(complete=True,optimizer_updates_bitexact_replayed=total,weights_and_validation_reexecuted_exact=True,matched_draws=True,parent_matches_v287=True,native_pairs_structurally_verified=native,native_generation_reexecuted=False,parent=summarize(r['parent_validation']),results=summary,promotion=False)
 (ROOT/'training/reports/notochord-v292-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
