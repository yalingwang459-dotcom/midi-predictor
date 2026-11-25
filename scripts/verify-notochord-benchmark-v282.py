"""All trace arithmetic/metrics plus four fixed native trajectory replays."""
import json,gzip,sys,importlib.util,contextlib,io,random,math,gc
from pathlib import Path
from fractions import Fraction as Q
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags,sha

def seed_all(seed):torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/notochord-v282-benchmark.json').read_text());pp=ROOT/'training/reports/notochord-v282-benchmark-protocol.json';p=json.loads(pp.read_text());tp=ROOT/'training/research-archives/notochord-v282/traces.json.gz';assert sha(pp)==r['protocol_sha256'] and sha(tp)==r['trace_sha256'];ds=json.loads(gzip.decompress(tp.read_bytes()));cases={c['case']:c for c in p['cases']};assert len(ds)==76;seen=set();times=[];pairs_count=0;leaps=0;intervals=0;maximum_same=0
 import itertools
 for d in ds:
  key=(d['case'],d['base_sampling_seed']);assert key not in seen;seen.add(key);c=cases[d['case']];assert d['actual_sampling_seed']==d['base_sampling_seed']+1000*d['case'];enc=encode_event_prefix(c['prefix'],len(c['prefix'])-1,80);clock=Q(str(enc['query_clock_seconds']));assert len(d['notes'])==len(d['native_pairs'])==len(d['request_ms'])==24 and d['complete24']
  for note,pair,ms in zip(d['notes'],d['native_pairs'],d['request_ms']):
   on,off=pair['on'],pair['off'];assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and on['time']>=0 and off['time']>0;clock+=Q(str(on['time']));assert note['pitch']==on['pitch'] and note['start_beat']==float(clock*80/60) and note['duration_beats']==float(Q(str(off['time']))*80/60);assert note['velocity']==round(on['vel']);clock+=Q(str(off['time']));assert np.isfinite(ms) and ms>0;times.append(ms);pairs_count+=1
  pitches=[n['pitch'] for n in d['notes']];assert flags(pitches)==d['flags'];maximum_same=max(maximum_same,max(sum(1 for _ in g) for _,g in itertools.groupby(pitches)));leaps+=sum(abs(b-a)>12 for a,b in zip(pitches,pitches[1:]));intervals+=len(pitches)-1
 assert seen=={(i,seed) for i in range(38) for seed in (17,29)} and pairs_count==1824
 for summary in r['runs']:
  selected=[d for d in ds if d['base_sampling_seed']==summary['base_sampling_seed'] and d['domain']==summary['domain']];assert summary['cases']==len(selected) and summary['complete24']==sum(d['complete24'] for d in selected)
  for k,count in summary['flag_counts'].items():assert count==sum(d['flags'][k] for d in selected)
 for percent in (50,95,99):assert float(np.percentile(times,percent))==r['latency_ms'][f'p{percent}']
 assert max(times)==r['latency_ms']['max'];obj,_=loader.safe_checkpoint();source=loader.core_module();model=source.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);del obj;gc.collect();model.eval();cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);replayed=0
 # Both same3 sampling streams and both first-real-prefix streams, chosen by fixture identity.
 for d in ds:
  if d['case'] not in (10,12):continue
  c=cases[d['case']];events=list(encode_event_prefix(c['prefix'],len(c['prefix'])-1,80)['events']);seed_all(d['actual_sampling_seed'])
  for pair in d['native_pairs']:
   with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
    model.reset()
    for e in events:model.feed(**e)
    on=model.sample(cons=cons,order='vtip',predict_end=True).as_dict();model.feed(**on);off=model.sample(cons=cons,order='vtip',predict_end=True).as_dict()
   assert on==pair['on'] and off==pair['off'],'Native seeded replay changed';events.extend((on,off));replayed+=1
 assert replayed==96
 out=dict(complete=True,all76trajectories_and1824native_note_pairs_structurally_verified=True,all_flags_and_latency_percentiles_recomputed=True,fixed4trajectories_exactly_replayed=True,native_note_pairs_reexecuted=96,additional_descriptive_diagnostics=dict(maximum_generated_same_pitch_run=maximum_same,octave_exceeding_intervals=leaps,total_generated_intervals=intervals,scope='Posthoc all-trajectory descriptions, not aesthetic acceptance criteria.'),optimizer_updates=0,music_quality_verified=False,minimum_mac_latency_certified=False,installed=False)
 (ROOT/'training/reports/notochord-v282-benchmark-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
