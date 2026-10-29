#!/usr/bin/env python3
import hashlib,importlib.util,json,statistics,sys,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.motif_plan import MotifPlanModel,seed_length
from training.indexed_note_data import IndexedNotes,STYLES
from training.native_history_experiment import NativeIndex
from training.native_note_records import unpack_record
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('trainer',Path(__file__).with_name('train-motif-plan.py'));trainer=importlib.util.module_from_spec(s);s.loader.exec_module(trainer)

def main():
 torch.set_num_threads(1);root=ROOT/'training/runs/motif-posterior-v57';root.mkdir(exist_ok=False);parent=ROOT/'training/data/repertoire-cleared-personal-v45';pm=json.loads((parent/'manifest.json').read_text());old=IndexedNotes(parent/'validation.jsonl',pm['files']['validation.jsonl']);native=ROOT/'training/data/native-history-personal-v51';nm=json.loads((native/'manifest.json').read_text());new=NativeIndex(native/'validation.jsonl',nm['splits']['validation']['sha256']);roster=[];used=set()
 for c in json.loads((ROOT/'training/runs/expanded-repertoire-v46/frozen-prompts.json').read_text()):roster.append(dict(id='old:'+c['composition'],index=c['index'],native=False,composition=c['composition']));used.add(c['composition'])
 for c in json.loads((ROOT/'training/runs/restored-history-v52/frozen-evaluation.json').read_text())['extended_rollouts']:roster.append(dict(id='extended:'+c['composition'],index=c['index'],native=True,composition=c['composition']));used.add(c['composition'])
 fresh=[]
 for style in STYLES:
  groups={}
  for i,(ss,g,n,*_) in enumerate(new.meta):
   if ss==style and n>=8 and g not in used:groups.setdefault(g,i)
  chosen=sorted(groups,key=lambda g:hashlib.sha256(('v56:'+g).encode()).hexdigest())[:6];assert len(chosen)==6
  for g in chosen:fresh.append(dict(id='fresh:'+g,index=groups[g],native=True,composition=g));used.add(g)
 roster+=fresh;spec=dict(source_roster=roster,fresh_works=[c['composition'] for c in fresh],cold_pitches=list(range(128)),cold_meters=[14,2],duration_seeds=[0,1,2]);(root/'frozen-roster.json').write_text(json.dumps(spec,indent=2)+'\n');cp=ROOT/'training/runs/motif-plan-v55/planned.pt';state=torch.load(cp,weights_only=True);m=MotifPlanModel();m.load_state_dict(state['model'],strict=True);m.eval();m.duration_strategy='posterior';runs=[]
 for seed in (0,1,2):
  m.duration_seed=seed;cases=[];start=time.perf_counter()
  for c in roster:
   row=(new if c['native'] else old).row(c['index']);notes,target=unpack_record(row);cases.append(dict(id=c['id'],result=trainer.rollout(m,notes,row['observed_timing'],True)))
  for meter in (14,2):
   for pitch in range(128):cases.append(dict(id=f'cold:{meter}:{pitch}',result=trainer.rollout(m,[(0,0,pitch,24,80)],[[meter,0]],True)))
  assert len(cases)==322
  for c in cases:
   events=c['result']['events'];assert len(events)==24 and all(0<=n[2]<=127 and n[3]>0 and 1<=n[4]<=127 for n in events);assert all(b[0]>=a[0]+a[3] for a,b in zip(events,events[1:]))
  pats=[c['result']['pattern']['attack_order'] for c in cases];plans=[p for c in cases for p in c['result']['plans']];summary=dict(cases=len(cases),same24=sum(p['same_pitch']==24 for p in pats),alternating24=sum(p['alternating_pitch']==24 for p in pats),max_same=max(p['same_pitch'] for p in pats),max_alternating=max(p['alternating_pitch'] for p in pats),mean_unique_pitches=statistics.mean(len({n[2] for n in c['result']['events']}) for c in cases),planned_lengths=dict(Counter(p['length'] for p in plans)),nonminimal_span_steps=sum(p['length']>seed_length(p['period']) for p in plans),seconds=time.perf_counter()-start)
  item=dict(duration_seed=seed,summary=summary,cases=cases);runs.append(item);(root/'partial.json').write_text(json.dumps(runs,indent=2)+'\n');print(json.dumps(dict(seed=seed,**summary)),flush=True)
 assert trainer.sha(parent/'test.jsonl')==pm['files']['test.jsonl'];report=dict(checkpoint_sha256=trainer.sha(cp),trained_predictor_updates=512,new_optimizer_updates=0,runs=runs,regression_pass=all(r['summary']['same24']==0 and r['summary']['alternating24']==0 and r['summary']['nonminimal_span_steps']>0 for r in runs),all_trajectories=966,fresh_validation_compositions=18,new_test_sealed=True,installed_in_desktop=False,music_quality_verified=False,scope='Explicit posterior-duration generative decoding, not a claim of weights-only repair; no repeat cap or probability modification. No bestseedselection. Regression success is not universal guarantee or musicality certification.')
 (ROOT/'training/reports/motif-posterior-v57-regression.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
