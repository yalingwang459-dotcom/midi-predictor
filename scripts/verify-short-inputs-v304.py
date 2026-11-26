"""Validate supplementary short input provenance, flags and fixed native replays."""
import contextlib,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);p=json.loads((ROOT/'training/reports/context-length-v304-short-protocol.json').read_text());r=json.loads((ROOT/'training/reports/context-length-v304-short-native.json').read_text());cases={c['name']:c for c in p['cases']};sourcecases=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text())['cases'];assert len(cases)==30;unique={}
 for c in cases.values():
  assert len(c['events'])==2*c['length'] and c['length'] in (1,2);unique[json.dumps(c['events'],sort_keys=True)]=c['length']
  for i in c['source_cases']:assert encode_event_prefix(sourcecases[i]['prefix'][:c['length']],c['length']-1,80)['events']==c['events']
 assert len(unique)==15 and sum(v==1 for v in unique.values())==6 and sum(v==2 for v in unique.values())==9
 parent=r['results'][0]['records'];byparent={d['name']:d for d in parent};obj,_=loader.safe_checkpoint();core=loader.core_module();cache=Path('/workspace/pretrained-model-cache/notochord-v282');cons=core.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);selected={next(c['name'] for c in cases.values() if c['length']==n) for n in (1,2)};selected.add(next(c['name'] for c in cases.values() if c['length']==2 and c['events'][0]['pitch']==c['events'][2]['pitch']==65));count=0;regenerated=0;summaries=[]
 for result in r['results']:
  assert len(result['records'])==30
  for d in result['records']:
   assert d['name'] in cases and d['length']==cases[d['name']]['length'];assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags']
   for pair in d['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']>0 and pair['off']['vel']==0 and pair['off']['time']>0;count+=1
  m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
  if result['arm']!='parent':
   hp=cache/f"v304-{result['arm']}-{result['seed']}-head.safetensors";assert hashlib.sha256(hp.read_bytes()).hexdigest()==result['head_sha256'];m.projection('p').load_state_dict(load_file(str(hp)),strict=True)
  with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
   for d in result['records']:
    if d['name'] not in selected:continue
    c=cases[d['name']];m.reset()
    for e in c['events']:m.feed(**e)
    torch.manual_seed(c['actual_seed']);np.random.seed(c['actual_seed']);random.seed(c['actual_seed'])
    for pair in d['pairs']:
     on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on==pair['on'] and off==pair['off'];regenerated+=1
  summary=dict(arm=result['arm'],seed=result['seed'],lengths=[])
  for length in (1,2):
   ds=[d for d in result['records'] if d['length']==length];summary['lengths'].append(dict(length=length,cases=len(ds),complete=sum(len(d['pairs'])==24 for d in ds),same8=sum(d['flags']['same8'] for d in ds),alternating8=sum(d['flags']['alternating8'] for d in ds),removed_same8=sum(byparent[d['name']]['flags']['same8'] and not d['flags']['same8'] for d in ds if len(d['pairs'])==len(byparent[d['name']]['pairs'])==24),introduced_same8=sum(not byparent[d['name']]['flags']['same8'] and d['flags']['same8'] for d in ds if len(d['pairs'])==len(byparent[d['name']]['pairs'])==24)))
  summaries.append(summary)
 out=dict(complete=True,unique_short_inputs=15,native_pairs_structurally_verified=count,selected_native_pairs_exact_regenerated=regenerated,case_names_exact_regenerated=sorted(selected),summaries=summaries,scope='Supplement fixed AFTER primary80outputs, BEFORE supplementary outputs; training/primaryresults unchanged.30streams from15unique1/2noteinputs, not independentworks/musicity.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/context-length-v304-short-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
