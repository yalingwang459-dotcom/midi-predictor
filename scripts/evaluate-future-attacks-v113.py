#!/usr/bin/env python3
"""All four final cores on permanently reserved v112 regression works."""
import gzip,hashlib,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace
from training.adjacent_written_attack import adjacent_features
from training.register_written_attack import RegisterWrittenModel,evaluate,rollout
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def prepare():
 base=ROOT/'training/evaluation-reserved/fresh-melodies-v112';manifest=json.loads((base/'model-manifest.json').read_text())
 for p,h in manifest['inputs'].items():assert sha((ROOT/p).read_bytes())==h
 rows=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/fresh-heldout-v112/evaluation-records.jsonl.gz').read_bytes()).splitlines()];lines=json.loads((base/'notation-lines.json').read_text())['lines'];roster=json.loads((base/'roster.json').read_text())['roster'];cache={};views=[];timings=[];states=[]
 for key,item in lines.items():
  ts,tr=encode_written_events(item['resolved_events'],include_silence=True);tv,sv,_=timing_trace(ts,tr);cache[key]=ts,tv,sv
 for row in rows:
  ts,tv,sv=cache[row['source_line']];p=row['source_previous_event_index'];s=max(0,p-63);assert ts[s:p+1]==row['observed'] and ts[row['source_target_event_index']]==row['target'];timings.append(tv[s:p+1]);states.append(sv[p]);views.append([a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(row['observed']),tv[s:p+1],row['observed'])])
 return rows,roster,views,timings,states

def summarize(cases):
 ds=[diagnose(c['events']) for c in cases]
 return dict(n=len(cases),same24=sum(d['longest_same_pitch_run']>=24 for d in ds),persistent_cycles=sum(any(p['maximum_full_repetitions']*p['period_attacks']>=24 for p in d['pitch_cycles']) for d in ds),bounds=sum(d['physical_midi_bound_attacks']>0 for d in ds),stops=sum(c['stopped'] is not None for c in cases),diagnostics=ds)
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,roster,views,timings,states=prepare();prior=json.loads((ROOT/'training/reports/future-attacks-v113-training.json').read_text());assert prior['complete'];p=prior['protocol']['source_protocol'];ds,ws=p['durations'],p['waits'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};results=[]
 for arm in prior['results']:
  path=ROOT/arm['weight_path'];assert sha(path.read_bytes())==arm['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));metrics=evaluate(m,rows,list(range(len(rows))),views,dv,wv);domains={d:evaluate(m,rows,[i for i,r in enumerate(rows) if r['domain']==d],views,dv,wv) for d in sorted({r['domain'] for r in rows})};rolls=[]
  for horizon in [32,96]:
   cases=[dict(roster_index=k,**rollout(m,rows[r['record_index']],timings[r['record_index']],states[r['record_index']],ds,ws,True,attacks=horizon)) for k,r in enumerate(roster)];rolls.append(dict(attacks=horizon,**summarize(cases),cases=cases,domains={d:summarize([c for c,r in zip(cases,roster) if r['domain']==d]) for d in domains}));print(arm['seed'],arm['variant'],horizon,{k:v for k,v in rolls[-1].items() if k in ['same24','persistent_cycles','bounds','stops']},flush=True)
  assert sha(path.read_bytes())==arm['weight_sha256'];results.append(dict(seed=arm['seed'],variant=arm['variant'],weight_sha256=arm['weight_sha256'],source_metrics=metrics,source_domains=domains,rollouts=rolls))
 (ROOT/'training/reports/future-attacks-v113-reserved-regression.json').write_text(json.dumps(dict(results=results,training_report_sha256=sha((ROOT/'training/reports/future-attacks-v113-training.json').read_bytes()),all_four_fixed_finals=True,optimizer_updates=0,music_quality_verified=False,installed=False,limits='v112 is reused regression, not untouched validation. Duet and accompanied-vocal domains separate, not certified solo. No source rows used for auxiliary labels or optimization.'),indent=2)+'\n')
if __name__=='__main__':main()
