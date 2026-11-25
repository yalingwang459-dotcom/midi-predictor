"""Replay actual optimizer draws and verify source metrics and native flags."""
import importlib.util,json,sys,hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);report=json.loads((ROOT/'training/reports/notochord-v288-adaptation.json').read_text());baseline=json.loads((ROOT/'training/reports/notochord-v287-source-baseline.json').read_text());records=baseline['decisions'];idx={d['row']:i for i,d in enumerate(records)};cache=Path('/workspace/pretrained-model-cache/notochord-v282');features=load_file(str(cache/'v287-source-features.safetensors'));obj,_=loader.safe_checkpoint();source=loader.core_module();updates=0;pairs=0
 for run in report['results']:
  model=source.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();head=model.projection('p');opt=torch.optim.AdamW(head.parameters(),lr=.0001)
  for expected,draws in zip(run['losses'],run['training_row_draws']):
   ids=[idx[r] for r in draws];assert all(records[i]['split']=='train' for i in ids);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(features['features'][ids]),features['targets'][ids]);assert float(loss.detach())==expected;loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();updates+=1
  p=cache/f"v288-seed{run['seed']}-pitch-head.safetensors";assert hashlib.sha256(p.read_bytes()).hexdigest()==run['head_sha256'];state=load_file(str(p));assert all(torch.equal(v,state[k]) for k,v in head.state_dict().items())
  with torch.inference_mode():
   lp=head(features['features']).log_softmax(-1);pred=lp.argmax(-1)
   for summary in run['source']:
    ids=[i for i,d in enumerate(records) if d['split']==summary['split'] and d['kind']==summary['kind']];acc=float((pred[ids]==features['targets'][ids]).float().mean());nll=float(-lp[ids,features['targets'][ids]].mean());assert abs(acc-summary['conditional_top1'])<1e-7 and abs(nll-summary['target_nll'])<1e-7
  for d in run['native_four_fixture_diagnostics']:
   assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
   for p in d['pairs']:assert p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0;pairs+=1
 assert updates==128 and pairs==192
 out=dict(complete=True,optimizer_updates_bitexactly_replayed=updates,source_metrics_recomputed=True,native_pairs_structurally_verified=pairs,native_generation_reexecuted_in_verifier=False,promotion=False,reason='Both seeds lose conditional validation exit accuracy and genuine-repeat accuracy; native loops persist.')
 (ROOT/'training/reports/notochord-v288-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
