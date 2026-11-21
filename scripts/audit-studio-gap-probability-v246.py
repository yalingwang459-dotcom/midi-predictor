"""Fixed model/seed raw probability selection comparison; no retraining or repair."""
import json,gzip,sys
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.relative_midi_model import RelativeMidiModel
from training.probability_continuation_probe import probability_probe

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-gap-probability-v246.json';base=ROOT/'training/reports/studio-gap-only-v245.json';r=json.loads(base.read_text());v=json.loads((ROOT/'training/reports/studio-gap-only-v245-protocol.json').read_text())['vocab'];cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];models=[dict(seed=x['seed'],arm=x['arm'],path=f"training/research-archives/studio-gap-only-v245/{x['arm']}-{x['seed']}-1024.pt",sha256=x['checkpoint_sha256']) for x in r['runs']];controls=json.loads((ROOT/'training/reports/studio-solo-flute-v240.json').read_text());models += [dict(seed=x['seed'],arm='expanded',path=f"training/research-archives/studio-solo-flute-v240/expanded-{x['seed']}-1024.pt",sha256=x['checkpoint_sha256']) for x in controls['runs'] if x['arm']=='expanded'];pp=ROOT/'training/reports/studio-gap-probability-v246-protocol.json';drawseeds=[11,23,37,41,53,67,79,97];modes=['greedy','pitch_sample','all_sample'];folder=ROOT/'training/research-archives/studio-gap-probability-v246';folder.mkdir(exist_ok=True)
 p=dict(date='2026-11-21',base_report_sha256=sha(base),models=models,cases=cases,vocab=v,modes=modes,draw_seeds=drawseeds,seed_rule='241000000+draw_seed*100+case_index, same uniform stream across models and both sampled arms; consume5uniforms/step even pitch-only. Common random numbers, not independent paired draws.',baseline_probability_report_sha256=sha(ROOT/'training/reports/studio-probability-selection-v241.json'),timing_minimum_relative_event_overlap_reduction=.2,design='Four frozen models, unchanged v241prefixes, draw seeds and common uniforms. Explicit GAPcontract: current observed full rectangle duration plus selected nonnegative wait; fifth onset head unused, not clamped. Expanded-v240 gap decoding is decode-only control versus saved v241delta traces; gap-only-v245 versus expanded gap is matched training comparison. Zero overlap structural, NOT learned benefit. No new pitch masking, correction, reroll, top-k/p, temperature or best seed. Retain complete failures. Actual onset diversity measured from derived starts, never dormant head.',limits='Reused12synthetic4/4prefixes,2clock-consistency candidate models; saved v241expanded matched controls reused,8drawseeds/case. Correlated windows/common random numbers, not broad music or source-blind testing. Zero loops can be random noise; inspect jumps/overlap/invalids but these proxies are not aesthetic gold. No promotion without listening and hardware evidence.',optimizer_updates=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 runs=[]
 for spec in models:
  assert sha(ROOT/spec['path'])==spec['sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);m.eval();rows=[];old=None
  with torch.inference_mode():
   for ci,case in enumerate(cases):
    prefix=[dict(pitch=q,start_beat=i*.5,duration_beats=.5,velocity=80) for i,q in enumerate(case['pitches'])]
    for mode in modes:
     for ds in ([None] if mode=='greedy' else drawseeds):
      g=torch.Generator().manual_seed(241000000+ds*100+ci) if ds is not None else None;out=probability_probe(m,prefix,[4,4],v,mode,g,timing_contract='gap');assert out['cache_argmax_mismatches']==out['sampling_cache_mismatches']==0
      rows.append(dict(case=case['name'],case_index=ci,draw_seed=ds,**out))
  path=folder/f"{spec['arm']}-{spec['seed']}.json.gz";path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));runs.append(dict(**spec,trace_path=str(path.relative_to(ROOT)),trace_sha256=sha(path),trajectories=len(rows)));print('FINISHED',spec['arm'],spec['seed'],len(rows),flush=True)
 summary=[]
 for run in runs:
  rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()))
  for mode in modes:
   items=[x for x in rows if x['mode']==mode];summary.append(dict(seed=run['seed'],arm=run['arm'],mode=mode,cases=len(items),complete24=sum(x['complete24'] for x in items),flags={k:sum(x[k] for x in items) for k in ['same4','same8','alternating8','constant_interval8','same_direction12']},overlap_cases=sum(x['overlap_events']>0 for x in items),large_leap_cases=sum(any(abs(q['classes'][0]-127)>12 for q in x['raw']) for x in items),one_duration_cases=sum(x['duration_class_count']==1 for x in items),one_onset_cases=sum(x['onset_class_count']==1 for x in items),overlap_events=sum(x['overlap_events'] for x in items),stops=dict(Counter(x['stop'] for x in items))))
 out=dict(complete=True,protocol_sha256=sha(pp),baseline_probability_report_sha256=p['baseline_probability_report_sha256'],runs=runs,summary=summary,trajectories=sum(x['trajectories'] for x in runs),timing_contract='gap',zero_overlap_is_structural=True,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);rp.write_text(json.dumps(out,indent=2)+'\n');print('COMPLETE',out['trajectories'],flush=True)
if __name__=='__main__':main()
