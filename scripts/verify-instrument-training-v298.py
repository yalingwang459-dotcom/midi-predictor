"""Replay corpus trial updates, recompute source metrics and selected native trajectories."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-instrument-corpus-v298.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');r=json.loads((ROOT/'training/reports/instrument-corpus-v298-training.json').read_text());protocol=json.loads((ROOT/'training/reports/instrument-corpus-v298-protocol.json').read_text());datasets={}
 for arm,version in [('vocal',289),('instrumental',298)]:
  fp=cache/f'v{version}-source-features.safetensors';assert hashlib.sha256(fp.read_bytes()).hexdigest()==protocol['datasets'][arm]['features_sha256'];data=load_file(str(fp));data['records']=json.loads((ROOT/f'training/reports/notochord-v{version}-source-baseline.json').read_text())['decisions'];datasets[arm]=data
 obj,_=study.loader.safe_checkpoint();source=study.loader.core_module();total=0;native_pairs=0;regenerated=0;cases=json.loads((ROOT/'training/reports/instrument-corpus-v298-native-protocol.json').read_text());case_by_name={d['name']:d for d in cases};cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 for run in r['results']:
  m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();head=m.projection('p');opt=torch.optim.AdamW(head.parameters(),lr=1e-4);data=datasets[run['arm']];pool=protocol['datasets'][run['arm']]['train_row_ids'];rng=random.Random(run['seed'])
  for expected,ids in zip(run['losses'],run['row_draws']):
   assert rng.choices(pool,k=48)==ids;opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(data['features'][ids]),data['targets'][ids]);assert float(loss.detach())==expected;loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();total+=1
  hp=cache/f"v298-{run['arm']}-{run['seed']}-head.safetensors";assert hashlib.sha256(hp.read_bytes()).hexdigest()==run['head_sha256'];state=load_file(str(hp));assert all(torch.equal(v,state[k]) for k,v in head.state_dict().items())
  with torch.inference_mode():
   for arm,d in datasets.items():
    lp=head(d['features']).log_softmax(-1);pred=lp.argmax(-1);ids=protocol['datasets'][arm]['development_row_ids']
    for metric in run['source_development'][arm]:
     selected=[i for i in ids if d['records'][i]['kind']==metric['kind']];assert int((pred[selected]==d['targets'][selected]).sum())==metric['correct'];assert abs(float(-lp[selected,d['targets'][selected]].mean())-metric['mean_nll'])<1e-7
  for d in run['native']:
   assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
   for p in d['pairs']:assert p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0 and p['off']['time']>0;native_pairs+=1
  if run['arm']=='instrumental':
   for d in run['native']:
    if d['name'] not in ('old10-stream17','Rieding-movement1-stream17'):continue
    case=case_by_name[d['name']]
    with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
     m.reset()
     for e in case['events']:m.feed(**e)
     torch.manual_seed(case['seed']);np.random.seed(case['seed']);random.seed(case['seed'])
     for p in d['pairs']:
      on=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**off);assert on==p['on'] and off==p['off'];regenerated+=1
 old=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v282/traces.json.gz').read_bytes()))
 for d in r['parent_native']:
  assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
  if d['name'].startswith('old'):
   case=int(d['name'].split('-')[0][3:]);stream=int(d['name'].split('stream')[-1]);expected=next(x for x in old if x['case']==case and x['base_sampling_seed']==stream);assert expected['native_pairs']==d['pairs']
 assert total==256 and native_pairs==sum(len(d['pairs']) for run in r['results'] for d in run['native']) and regenerated==sum(len(d['pairs']) for run in r['results'] if run['arm']=='instrumental' for d in run['native'] if d['name'] in ('old10-stream17','Rieding-movement1-stream17'))
 out=dict(complete=True,actual_optimizer_updates_bitexact_replayed=total,weights_and_source_metrics_verified=True,paired_uniform_RNG_schedule_verified=True,trained_native_pairs_structurally_verified=native_pairs,selected_trained_native_pairs_exactly_regenerated=regenerated,parent_four_original_trajectories_exact=True,checkpoint_scope='External cache only, not Git backup',promotion=False)
 (ROOT/'training/reports/instrument-corpus-v298-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
