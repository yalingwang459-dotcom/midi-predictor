"""Recompute order diagnostics and independently regenerate four pitch-first traces."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys,random
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/notochord-v300-order.json').read_text());tp=ROOT/'training/research-archives/notochord-v300/order-traces.json.gz';assert hashlib.sha256(tp.read_bytes()).hexdigest()==r['trace_sha256'];ds=json.loads(gzip.decompress(tp.read_bytes()));assert len(ds)==152;old=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v282/traces.json.gz').read_bytes()));old={(d['case'],d['base_sampling_seed']):d for d in old};seen=set();pairs=0
 for d in ds:
  key=d['order'],d['case'],d['stream'];assert key not in seen;seen.add(key);assert d['actual_seed']==d['stream']+1000*d['case'];assert flags([p['on']['pitch'] for p in d['pairs']])==d['flags'];assert d['complete']==(len(d['pairs'])==24)
  if d['order']=='vtip':assert d['pairs']==old[d['case'],d['stream']]['native_pairs']
  for p in d['pairs']:assert p['on']['inst']==p['off']['inst']==1 and p['on']['pitch']==p['off']['pitch'] and p['on']['vel']>0 and p['off']['vel']==0 and p['on']['time']>=0 and p['off']['time']>0;pairs+=1
 for summary in r['summaries']:
  selected=[d for d in ds if all(d[k]==summary[k] for k in ('order','domain','stream'))];assert len(selected)==summary['n'] and sum(d['complete'] for d in selected)==summary['complete']
  for flag,value in summary['flags'].items():assert sum(d['flags'][flag] for d in selected)==value
 obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);cases=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text())['cases'];regenerated=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for d in ds:
   if d['order']!='ipvt' or d['case'] not in (10,12):continue
   c=cases[d['case']];m.reset()
   for e in encode_event_prefix(c['prefix'],len(c['prefix'])-1,80)['events']:m.feed(**e)
   torch.manual_seed(d['actual_seed']);np.random.seed(d['actual_seed']);random.seed(d['actual_seed'])
   for p in d['pairs']:
    on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on==p['on'] and off==p['off'];regenerated+=1
 comparison=[]
 for flag in ('same8','alternating8','same_direction12','constant_interval8'):
  paired=[(next(d for d in ds if d['order']=='vtip' and d['case']==i and d['stream']==seed),next(d for d in ds if d['order']=='ipvt' and d['case']==i and d['stream']==seed)) for i in range(38) for seed in (17,29)];complete=[(a,b) for a,b in paired if a['complete'] and b['complete']];comparison.append(dict(flag=flag,paired_complete=len(complete),old_failed=sum(a['flags'][flag] for a,b in complete),pitch_first_failed=sum(b['flags'][flag] for a,b in complete),removed=sum(a['flags'][flag] and not b['flags'][flag] for a,b in complete),introduced=sum(not a['flags'][flag] and b['flags'][flag] for a,b in complete)))
 out=dict(complete=True,native_pairs_structurally_verified=pairs,original_v282_trajectories_exact=76,pitch_first_pairs_exactly_regenerated=regenerated,all_flags_recomputed=True,paired_complete_comparison=comparison,scope='Sampling order changes stochastic factorization/RNG assignment. Not a pure weight effect or musicality acceptance. Observer context assertions executed in primary run, not independently reexecuted on every query here.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/notochord-v300-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
