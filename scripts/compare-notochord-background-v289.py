"""Compare both small/expanded-background heads on identical cached source rows."""
import json,sys,hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file
import importlib.util
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');f=load_file(str(cache/'v289-source-features.safetensors'));oldf=load_file(str(cache/'v287-source-features.safetensors'));records=json.loads((ROOT/'training/reports/notochord-v289-source-baseline.json').read_text())['decisions'];lookup={r['row']:i for i,r in enumerate(records)};indices=[lookup[i] for i in oldf['row_ids'].tolist()];assert torch.allclose(f['features'][indices],oldf['features'],atol=2e-5,rtol=1e-4);maxdiff=float((f['features'][indices]-oldf['features']).abs().max());obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();head=m.projection('p');results=[]
 with torch.inference_mode():
  for stage,seed in [('parent',None)]+[(v,s) for v in ('v288','v289') for s in (17,29)]:
   if stage!='parent':head.load_state_dict(load_file(str(cache/f'{stage}-seed{seed}-pitch-head.safetensors')),strict=True)
   lp=head(f['features']).log_softmax(-1);pred=lp.argmax(-1);ds=[]
   for split in ('train','validation'):
    for kind in ('repeat_continue','repeat_exit','background'):
     ids=[i for i,r in enumerate(records) if r['split']==split and r['kind']==kind];ds.append(dict(split=split,kind=kind,count=len(ids),correct=int((pred[ids]==f['targets'][ids]).sum()),nll=float(-lp[ids,f['targets'][ids]].mean()),wrong_same_exits=sum(kind=='repeat_exit' and int(pred[i])==records[i]['previous'] for i in ids)))
   results.append(dict(stage=stage,seed=seed,full_source=ds))
 p288=json.loads((ROOT/'training/reports/notochord-v288-protocol.json').read_text());p289=json.loads((ROOT/'training/reports/notochord-v289-protocol.json').read_text());a=json.loads((ROOT/'training/reports/notochord-v288-adaptation.json').read_text());b=json.loads((ROOT/'training/reports/notochord-v289-adaptation.json').read_text());assert p288['train_row_ids']['repeat_continue']==p289['train_row_ids']['repeat_continue'] and p288['train_row_ids']['repeat_exit']==p289['train_row_ids']['repeat_exit']
 for x,y in zip(a['results'],b['results']):
  assert x['seed']==y['seed']
  for dx,dy in zip(x['training_row_draws'],y['training_row_draws']):assert dx[:24]==dy[:24]
 out=dict(complete=True,repeat_row_draws_matched=True,maximum_feature_difference=maxdiff,background_pool_old=64,background_pool_new=4488,source_comparisons=results,scope='Same fixed64updates each; changed background training pool and target exposures, not equal epochs or independent instrumental test. Conditional source metrics only.',optimizer_updates_in_comparison=0)
 (ROOT/'training/reports/notochord-v289-comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
