"""Compare native incremental accept with full replay, same per-request RNG."""
import contextlib, copy, gc, importlib.util, io, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix

def seed(n):torch.manual_seed(n);np.random.seed(n);random.seed(n)
def pair(model,cons):
 on=model.sample(cons=cons,order='vtip',predict_end=True).as_dict();model.feed(**on)
 off=model.sample(cons=cons,order='vtip',predict_end=True).as_dict();model.feed(**off)
 assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0
 return [on,off]
def main():
 torch.set_num_threads(1);obj,_=loader.safe_checkpoint();source=loader.core_module();a=source.Notochord(**obj['kw']['model']);a.load_state_dict(obj['model_state'],strict=True);a.eval();b=source.Notochord(**obj['kw']['model']);b.load_state_dict(obj['model_state'],strict=True);b.eval();del obj;gc.collect()
 cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 protocol=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text());results=[];inc=[];full=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for case_id in (10,12):
   c=protocol['cases'][case_id]
   for stream in (17,29):
    events=list(encode_event_prefix(c['prefix'],len(c['prefix'])-1,80)['events']);b.reset()
    for e in events:b.feed(**e)
    pairs=[]
    for i in range(24):
     request_seed=stream+1000*case_id+100000*i
     seed(request_seed);t=time.perf_counter();a.reset()
     for e in events:a.feed(**e)
     expected=pair(a,cons);full.append((time.perf_counter()-t)*1000)
     seed(request_seed);t=time.perf_counter();actual=pair(b,cons);inc.append((time.perf_counter()-t)*1000)
     assert expected==actual, (case_id,stream,i)
     events.extend(actual);pairs.append(actual)
    results.append(dict(case=case_id,stream=stream,pairs=pairs))
 out=dict(complete=True,exact_pair_matches=96,scope='Two fixtures, two per-request RNG streams; accepted events only. No preview/cancel/undo/edit transactions verified. Seed schedule differs from v282 and is not a replacement quality benchmark.',incremental_ms=dict(p50=float(np.percentile(inc,50)),p95=float(np.percentile(inc,95)),max=max(inc)),full_replay_ms=dict(p50=float(np.percentile(full,50)),p95=float(np.percentile(full,95)),max=max(full)),timing_scope='One-thread server CPU; includes accepted NoteOff feed. Excludes initial prefix, imports, model load, GUI/IPC/audio; no formal warmup; exploratory only, not Mac certification.',optimizer_updates=0,installed=False,results=results)
 p=ROOT/'training/reports/notochord-v283-incremental.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='results'},indent=2))
if __name__=='__main__':main()
