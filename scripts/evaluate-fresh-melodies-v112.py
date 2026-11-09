#!/usr/bin/env python3
"""Frozen six-model, six-work evaluation. Never trains or changes decoder."""
import gzip,hashlib,json,sys,time
from pathlib import Path
from fractions import Fraction
from collections import Counter
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace
from training.adjacent_written_attack import adjacent_features
from training.wider_register_model import WiderRegisterModel
from training.register_written_attack import evaluate,rollout
from training.attack_rollout_diagnostics import diagnose
B=ROOT/'training/evaluation-reserved/fresh-melodies-v112'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(cases):
 ds=[diagnose(c['events']) for c in cases]
 return dict(n=len(cases),same24=sum(d['longest_same_pitch_run']>=24 for d in ds),persistent_cycles=sum(any(p['maximum_full_repetitions']*p['period_attacks']>=24 for p in d['pitch_cycles']) for d in ds),bound_cases=sum(d['physical_midi_bound_attacks']>0 for d in ds),stops=sum(c['stopped'] is not None for c in cases),diagnostics=ds)
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);started=time.time()
 assert json.loads((ROOT/'training/reports/fresh-heldout-v112-source-verification.json').read_text())['all_checks_passed']
 models=[]
 for report,family in [('horn-expansion-v106-training.json','v106'),('gru-width-v111-training.json','v111')]:
  for r in json.loads((ROOT/'training/reports'/report).read_text())['results']:
   if family=='v106' and r['variant']!='expanded':continue
   p=r['learning_curve'][-1];hidden=48 if family=='v106' else r['width'];file=ROOT/p['weight_path'];assert sha(file)==p['weight_sha256']
   models.append(dict(family=family,seed=r['seed'],hidden=hidden,weight_path=p['weight_path'],weight_sha256=p['weight_sha256']))
 assert len(models)==6
 files=[B/'protocol.json',B/'roster.json',B/'notation-lines.json',ROOT/'training/research-archives/fresh-heldout-v112/evaluation-records.jsonl.gz']
 manifest=dict(models=models,inputs={str(p.relative_to(ROOT)):sha(p) for p in files},horizons=[32,96],checkpoint_selection='All predeclared final checkpoints and both seeds; no tuning',optimizer_updates=0)
 mf=B/'model-manifest.json'
 if mf.exists():assert json.loads(mf.read_text())==manifest
 else:mf.write_text(json.dumps(manifest,indent=2)+'\n')
 rows=[json.loads(s) for s in gzip.decompress(files[-1].read_bytes()).splitlines()];lines=json.loads((B/'notation-lines.json').read_text())['lines'];roster=json.loads((B/'roster.json').read_text())['roster'];cache={};views=[];timings=[];states=[]
 for key,item in lines.items():
  ts,tr=encode_written_events(item['resolved_events'],include_silence=True);tv,sv,_=timing_trace(ts,tr);cache[key]=(ts,tv,sv)
 for row in rows:
  ts,tv,sv=cache[row['source_line']];p=row['source_previous_event_index'];s=max(0,p-63);assert ts[s:p+1]==row['observed'] and ts[row['source_target_event_index']]==row['target'];timings.append(tv[s:p+1]);states.append(sv[p]);views.append([a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(row['observed']),tv[s:p+1],row['observed'])])
 protocol=json.loads((ROOT/'training/reports/horn-expansion-v106-protocol.json').read_text());durations=protocol['durations'];waits=protocol['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)}
 coverage=dict(unknown_duration=sum(r['target']['written_duration_quarters'] not in dv for r in rows),unknown_wait=sum(str(sum((Fraction(t['written_duration_quarters']) for t in r['target_intervening_timing']),Fraction(0))) not in wv for r in rows),n=len(rows))
 references=[]
 for r in roster:
  ts=cache[r['line']][0];future=[];wait=Fraction(0)
  for t in ts[r['source_target_event_index']:] :
   if t['pitch'] is None:wait+=Fraction(t['written_duration_quarters']);continue
   future.append(dict(**t,wait_quarters=str(wait)));wait=Fraction(0)
   if len(future)==32:break
  assert len(future)==32;references.append(dict(events=future,stopped=None))
 results=[]
 for spec in models:
  model=WiderRegisterModel(len(durations),len(waits),spec['hidden']);model.load_state_dict(load_file(str(ROOT/spec['weight_path'])));model.eval();metrics=evaluate(model,rows,list(range(len(rows))),views,dv,wv);domains={d:evaluate(model,rows,[i for i,r in enumerate(rows) if r['domain']==d],views,dv,wv) for d in sorted({r['domain'] for r in rows})};rolls=[]
  for horizon in [32,96]:
   cases=[dict(roster_index=k,**rollout(model,rows[r['record_index']],timings[r['record_index']],states[r['record_index']],durations,waits,True,attacks=horizon)) for k,r in enumerate(roster)];rolls.append(dict(attacks=horizon,**summary(cases),domains={d:summary([c for c,r in zip(cases,roster) if r['domain']==d]) for d in domains},cases=cases));print(spec['family'],spec['hidden'],spec['seed'],horizon,{k:v for k,v in rolls[-1].items() if k in ['same24','persistent_cycles','bound_cases','stops']},flush=True)
  assert sha(ROOT/spec['weight_path'])==spec['weight_sha256'];results.append(dict(model=spec,source_metrics=metrics,source_domains=domains,rollouts=rolls))
 for p in files:assert sha(p)==manifest['inputs'][str(p.relative_to(ROOT))]
 out=dict(manifest_sha256=sha(mf),timing_coverage=coverage,source32_reference=summary(references),results=results,optimizer_updates=0,weights_unchanged=True,music_quality_verified=False,installed=False,seconds=time.time()-started,decision='FRESH_DIAGNOSTIC_ONLY_NO_PROMOTION',limitations='Six works, three collection groups; correlated prefixes. Duet leading lines and accompanied songs are separate domains, not certified unaccompanied solos. Reference accuracy and structural checks do not certify musicality. This set becomes a regression set after this first evaluation.')
 (ROOT/'training/reports/fresh-heldout-v112-evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
