"""Native pretrained event baseline, fixed cases/seeds; NOT a Studio integration."""
import importlib.util,json,gzip,sys,time,random,gc,resource,contextlib,statistics,platform
from pathlib import Path
from fractions import Fraction as Q
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags,sha

def seed_all(seed):torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
def rss_bytes():
 try:
  for line in Path('/proc/self/status').read_text().splitlines():
   if line.startswith('VmRSS:'):return int(line.split()[1])*1024
 except OSError:return None

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/notochord-v282-benchmark.json';assert not rp.exists(),'Frozen completed baseline';candidates=[]
 fixtures=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes']
 for c in fixtures:candidates.append(dict(case=len(candidates),domain='synthetic',name=c['name'],prefix=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(c['pitches'])],reference_flags=None))
 realpp=ROOT/'training/reports/studio-real-prefixes-v279-protocol.json';real=json.loads(realpp.read_text())['roster']
 for c in real:candidates.append(dict(case=len(candidates),domain='TRAIN_real',name=c['group'],prefix=c['prefix'],reference_flags=c['reference_flags']))
 eligible=[];preflight=[]
 for c in candidates:
  try:enc=encode_event_prefix(c['prefix'],len(c['prefix'])-1,80,0);eligible.append((c,enc));preflight.append(dict(case=c['case'],eligible=True))
  except (ValueError,KeyError) as e:preflight.append(dict(case=c['case'],eligible=False,reason=str(e)))
 assert len(candidates)==38;pp=ROOT/'training/reports/notochord-v282-benchmark-protocol.json';protocol=dict(checkpoint_sha256=json.loads((ROOT/'training/reports/notochord-v282-download.json').read_text())['sha256'],strict_load_report_sha256=sha(ROOT/'training/reports/notochord-v282-load.json'),source_revision=loader.REV,cases=candidates,input_preflight=preflight,tempo=80,GMprogram=0,base_sampling_seeds=[17,29],actual_seed_rule='base_seed+1000*caseindex',acceptances=24,native_sampling='Notochord.sample(order=vtip,predict_end=True),all128pitches,Tdefaults1,nativeconstraints singleGMpiano,maxpolyphony1; nativeENDprobabilities recorded, no added stopthreshold',method='OneNOTE=nextnativeNoteOn then matchingnativeNoteOff. Native singlevoice support constraint, no repeat/direction cap, pitchrange filter, penalty, reroll or durationfloor. Invalid pair/duration/projectbounds stop preserved, no replacement. Each acceptance resets model and replays complete observed event prefix before twoeventqueries. Generated pairs feed exact nativeevents, not rounded rectangle re-encoding; derived rectangles are diagnostic only.',latency_scope='Warm cloud LinuxCPU1thread reset+full event-prefix feed+two native sample calls+pairvalidation. Does not include StudioUI/IPC/audio, imports or checkpointload; not Mac or end-to-end application certification.',limits='Onefixedpretrainedcheckpoint with2samplingstreams, not2independentlytrainedseeds. Source/script fixtures reused; Lakh overlap/weightlicense not established, not blind. Representation/sampling/instrumentclock differ from oldfiveheadargmax; no weight-only causal claim. Strictinputsubset rejects allunsupportedcases without replacements. No training or deployment.',optimizer_updates=0,installed=False)
 pp.write_text(json.dumps(protocol,indent=2)+'\n');start=time.perf_counter();obj,_=loader.safe_checkpoint();source=loader.core_module();model=source.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);del obj;gc.collect();model.eval();load_seconds=time.perf_counter()-start;resident=rss_bytes();cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);folder=ROOT/'training/research-archives/notochord-v282';folder.mkdir(exist_ok=True);debug=(folder/'native-debug.log').open('w');traces=[];latencies=[];runs=[]
 def request(events):
  t=time.perf_counter()
  with torch.inference_mode(),contextlib.redirect_stdout(debug):
   model.reset()
   for e in events:model.feed(**e)
   on=model.sample(cons=cons,order='vtip',predict_end=True).as_dict();model.feed(**on);off=model.sample(cons=cons,order='vtip',predict_end=True).as_dict()
  if not(on['inst']==off['inst']==1 and on['vel']>0 and off['vel']==0 and on['pitch']==off['pitch']):raise ValueError('Native pair not one matching single-voice note')
  if not(all(np.isfinite(e['time']) and e['time']>=0 for e in (on,off)) and off['time']>0):raise ValueError('Invalid native event time/duration; not floored/rerolled')
  return on,off,(time.perf_counter()-t)*1000
 # Three declared warmups, not selected for musical outcomes.
 warmups=[];warm=encode_event_prefix([dict(pitch=60,start_beat=0,duration_beats=.5,velocity=80)],0,80)
 for i in range(3):
  seed_all(i)
  try:on,off,ms=request(warm['events']);warmups.append(dict(milliseconds=ms,valid=True))
  except Exception as e:warmups.append(dict(valid=False,error=type(e).__name__+': '+str(e)))
 for base_seed in (17,29):
  records=[]
  for c,enc in eligible:
   actual_seed=base_seed+1000*c['case'];seed_all(actual_seed);events=[dict(e) for e in enc['events']];clock=Q(str(enc['query_clock_seconds']));notes=[];pairs=[];times=[];stop='completed'
   for step in range(24):
    started=time.perf_counter()
    try:
     on,off,ms=request(events);latencies.append(ms);times.append(ms);onset=clock+Q(str(on['time']));duration=Q(str(off['time']));n=dict(pitch=on['pitch'],start_beat=float(onset*80/60),duration_beats=float(duration*80/60),velocity=int(round(on['vel'])))
     if n['start_beat']+n['duration_beats']>256:raise ValueError('outside Studio project range')
     notes.append(n);pairs.append(dict(on=on,off=off));events.extend((dict(on),dict(off)));clock=onset+duration
    except Exception as e:
     stop=type(e).__name__+': '+str(e);latencies.append((time.perf_counter()-started)*1000) if not len(times)>step else None;break
   fl=flags([n['pitch'] for n in notes]);record=dict(case=c['case'],domain=c['domain'],name=c['name'],base_sampling_seed=base_seed,actual_sampling_seed=actual_seed,notes=notes,native_pairs=pairs,request_ms=times,complete24=len(notes)==24,stop=stop,flags=fl);records.append(record);print('CASE',base_seed,c['case'],len(notes),fl,stop,flush=True)
  traces.extend(records)
  for domain in ('synthetic','TRAIN_real'):
   selected=[x for x in records if x['domain']==domain];runs.append(dict(base_sampling_seed=base_seed,domain=domain,cases=len(selected),complete24=sum(x['complete24'] for x in selected),flag_counts={k:sum(x['flags'][k] for x in selected) for k in ('same8','alternating8','same_direction12','constant_interval8')},stops={x['stop']:sum(y['stop']==x['stop'] for y in selected) for x in selected if not x['complete24']}))
 debug.close();tp=folder/'traces.json.gz';tp.write_bytes(gzip.compress(json.dumps(traces,separators=(',',':')).encode(),mtime=0));percentiles={f'p{p}':float(np.percentile(latencies,p)) for p in (50,95,99)};out=dict(complete=True,protocol_sha256=sha(pp),trace_sha256=sha(tp),checkpoint_load_and_core_import_seconds=load_seconds,resident_bytes_after_load=resident,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cloud_cpu=platform.processor() or platform.machine(),torch_version=torch.__version__,threads=1,warmups=warmups,latency_ms=dict(requests=len(latencies),**percentiles,max=max(latencies)),input_candidates=38,input_eligible=len(eligible),input_rejections=[x for x in preflight if not x['eligible']],runs=runs,optimizer_updates=0,music_quality_verified=False,minimum_mac_latency_certified=False,full_Studio_request_certified=False,installed=False)
 rp.write_text(json.dumps(out,indent=2)+'\n');print('COMPLETE',json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
