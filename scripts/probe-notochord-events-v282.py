"""Small native one-on/one-off smoke test; no musical or timing repairs."""
import importlib.util,json,sys,torch,random,numpy as np,time,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix

def main():
 torch.set_num_threads(1);obj,_=loader.safe_checkpoint();source=loader.core_module();model=source.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);del obj;gc.collect();model.eval();torch.manual_seed(17);random.seed(17);np.random.seed(17)
 notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate([65,65,65])];enc=encode_event_prefix(notes,2,80);cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);t=time.perf_counter()
 with torch.inference_mode():
  model.reset()
  for e in enc['events']:model.feed(**e)
  on=model.sample(cons=cons,order='vtip',predict_end=True).as_dict();model.feed(**on);off=model.sample(cons=cons,order='vtip',predict_end=True).as_dict();model.feed(**off)
 report=dict(prefix=[65,65,65],sampling_seed=17,tempo=80,on=on,off=off,elapsed_ms=(time.perf_counter()-t)*1000,valid_one_note_pair=on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0,pitch_filter='all128pitches allowed',task_constraint='singleGMpiano,maxpolyphony1nativeconstraint',end_policy='record native ENDprobability, no imposed stopping threshold',optimizer_updates=0,installed=False,music_quality_verified=False,mac_latency_certified=False)
 (ROOT/'training/reports/notochord-v282-event-smoke.json').write_text(json.dumps(report,indent=2)+'\n');print('SMOKE',json.dumps(report))
if __name__=='__main__':main()
