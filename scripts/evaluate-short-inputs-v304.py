"""Predeclared supplementary one/two-note native suite; no model retraining."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);p=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text());unique={}
 for length in (1,2):
  for source in p['cases'][:12]:
   events=encode_event_prefix(source['prefix'][:length],length-1,80)['events'];key=json.dumps(events,sort_keys=True)
   if key not in unique:unique[key]=dict(length=length,events=events,source_cases=[])
   unique[key]['source_cases'].append(source['case'])
 inputs=list(unique.values());assert len(inputs)==15;cases=[]
 for i,d in enumerate(inputs):
  for stream in (17,29):cases.append(dict(name=f"short{d['length']}-input{i}-stream{stream}",actual_seed=500000+1000*i+stream,**d))
 assert len(cases)==30
 protocol=dict(date='2026-11-26',cases=cases,reason='Primary80nativecases had minimum3inputnotes; discovered during verification. This supplementary suite fixed before its native outputs, without changing training/primary80results. Allunique1/2note prefixes from original12syntheticfixtures, no pitch-specific output selection.',method='Samefixedsavedheads/parent,nativeIPVT,all128pitches,onepiano,maxpoly1,24acceptedpairs,no rerolls/caps/repairs. Uniqueinputdedup prevents claiming duplicateprefixes as independentworks. Two sampling streams, nottrainedseeds.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/context-length-v304-short-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');r=json.loads((ROOT/'training/reports/context-length-v304-training.json').read_text());obj,_=loader.safe_checkpoint();source=loader.core_module();cache=Path('/workspace/pretrained-model-cache/notochord-v282');cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);results=[]
 for identity in [dict(arm='parent',seed=None)]+[dict(arm=d['arm'],seed=d['seed'],head_sha256=d['head_sha256']) for d in r['results']]:
  m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
  if identity['arm']!='parent':
   hp=cache/f"v304-{identity['arm']}-{identity['seed']}-head.safetensors";assert hashlib.sha256(hp.read_bytes()).hexdigest()==identity['head_sha256'];m.projection('p').load_state_dict(load_file(str(hp)),strict=True)
  records=[]
  with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
   for c in cases:
    m.reset()
    for e in c['events']:m.feed(**e)
    torch.manual_seed(c['actual_seed']);np.random.seed(c['actual_seed']);random.seed(c['actual_seed']);pairs=[];error=None
    try:
     for _ in range(24):
      on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
    except Exception as ex:error=type(ex).__name__+': '+str(ex)
    records.append(dict(name=c['name'],length=c['length'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
  results.append(dict(**identity,records=records));print(identity['arm'],identity['seed'],'same8',sum(d['flags']['same8'] for d in records),'AB8',sum(d['flags']['alternating8'] for d in records),flush=True)
 out=dict(complete=True,optimizer_updates=0,results=results,scope=protocol['reason'],installed=False,music_quality_verified=False)
 (ROOT/'training/reports/context-length-v304-short-native.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
