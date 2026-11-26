"""Fixed native factorization baseline; no weight updates or pitch steering."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/notochord-v282-benchmark-protocol.json';tp=ROOT/'training/research-archives/notochord-v282/traces.json.gz';p=json.loads(pp.read_text());old=json.loads(gzip.decompress(tp.read_bytes()));protocol=dict(date='2026-11-26',parent_source_protocol_sha256=sha(pp),parent_trace_sha256=sha(tp),orders=['vtip','ipvt'],cases=38,sampling_streams=[17,29],actual_seed_rule='base_seed+1000*caseindex, same as v282',notes_per_trajectory=24,design='Same fixed original checkpoint/native single piano maxpoly1, all128pitches. Continuous exact-event replay/accept, no caps/rerolls/penalties/range narrowing or weight changes. vtip reconstructs full frozen v282 outcomes; ipvt chooses fixed instrument then pitch, velocity, time. Sampling order changes distribution and RNG assignment, not a weights-only causal comparison or matched musical note draws.',pitch_context_check='For every ipvt onset pitch query assert ctx=h_proj(observed h)+fixed instrument embedding, before any next time/velocity embedding. No gold future values. This is instrument-conditioned observed context, not h alone.',limits='Reused12synthetic/26realTRAINprefixes, not blind independent musicality/style certification. No Studio/installer or latency guarantee.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/notochord-v300-order-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);original=m._sample;current_order=[''];checks=[0];maximum=[0.]
 def observed(modality,ctx,event,cons):
  if current_order[0]=='ipvt' and modality=='p':
   expected=m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]));diff=float((ctx-expected).abs().max());maximum[0]=max(maximum[0],diff);assert torch.allclose(ctx,expected,atol=1e-6,rtol=1e-6),'Pitch query contains unexpected conditioning';checks[0]+=1
  return original(modality,ctx,event,cons)
 m._sample=observed;records=[];baseline_exact=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for order in protocol['orders']:
   current_order[0]=order
   for d in old:
    c=p['cases'][d['case']];m.reset()
    for e in encode_event_prefix(c['prefix'],len(c['prefix'])-1,80)['events']:m.feed(**e)
    torch.manual_seed(d['actual_sampling_seed']);np.random.seed(d['actual_sampling_seed']);random.seed(d['actual_sampling_seed']);pairs=[];error=None
    try:
     for i in range(24):
      on=m.sample(cons=cons,order=order,predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order=order,predict_end=True).as_dict();m.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
      if order=='vtip':assert pairs[-1]==d['native_pairs'][i];baseline_exact+=1
    except Exception as ex:
     if order=='vtip':raise
     error=type(ex).__name__+': '+str(ex)
    records.append(dict(order=order,case=d['case'],domain=d['domain'],stream=d['base_sampling_seed'],actual_seed=d['actual_sampling_seed'],pairs=pairs,complete=len(pairs)==24,error=error,flags=flags([x['on']['pitch'] for x in pairs])))
 assert baseline_exact==1824 and checks[0]>=sum(len(d['pairs']) for d in records if d['order']=='ipvt')
 folder=ROOT/'training/research-archives/notochord-v300';folder.mkdir(exist_ok=True);cp=folder/'order-traces.json.gz';cp.write_bytes(gzip.compress(json.dumps(records,separators=(',',':')).encode(),mtime=0));summaries=[]
 for order in protocol['orders']:
  for domain in ('synthetic','TRAIN_real'):
   for stream in (17,29):
    ds=[d for d in records if d['order']==order and d['domain']==domain and d['stream']==stream];summaries.append(dict(order=order,domain=domain,stream=stream,n=len(ds),complete=sum(d['complete'] for d in ds),flags={k:sum(d['flags'][k] for d in ds) for k in ('same8','alternating8','same_direction12','constant_interval8')}))
 out=dict(complete=True,trace_sha256=sha(cp),v282_native_pairs_exact=baseline_exact,ipvt_observed_context_checks=checks[0],max_context_difference=maximum[0],summaries=summaries,optimizer_updates=0,installed=False,music_quality_verified=False)
 (ROOT/'training/reports/notochord-v300-order.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
