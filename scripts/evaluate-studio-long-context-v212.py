#!/usr/bin/env python3
"""Source-frozen short/long real-context matrix under native meter-specific bounds."""
import gzip,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.relative_midi_model import RelativeMidiModel
from training.native_continuation_probe import probe,project_limit
from training.midi_observation import midi_note_history
from training.research_note_backend import prepare_history

def fingerprint(notes):return hashlib.sha256(json.dumps(notes,separators=(',',':')).encode()).hexdigest()
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-long-context-v212.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0new model evaluations or updates');return
 train,dev,_=load_candidates(ROOT);lines=train+[dev];models=[]
 for label,folder,arm,updates in [('parent','studio-relative-v203','relative',1024),('sparse','studio-repertoire-v206','old_only',512),('dense','studio-dense-history-v211','dense',512)]:
  report=json.loads((ROOT/f'training/reports/{folder}.json').read_text());vocab=json.loads((ROOT/f'training/reports/{folder}-protocol.json').read_text())['vocab']
  for seed in (17,29):
   run=next(x for x in report['runs'] if x['seed']==seed and x['arm']==arm);path=ROOT/f'training/research-archives/{folder}/{arm}-{seed}-{updates}.pt';assert sha(path)==run['checkpoint_sha256'];models.append(dict(label=label,seed=seed,path=str(path.relative_to(ROOT)),sha256=sha(path),vocab=vocab))
 cases=[]
 for line_index,line in enumerate(lines):
  limit=project_limit(line['meter']);eligible=[i for i in range(3,len(line['notes'])-24) if line['notes'][i+24]['start_beat']+line['notes'][i+24]['duration_beats']<=limit]
  if not eligible:continue
  indices=sorted({eligible[(len(eligible)-1)*q//4] for q in (1,2,3)})
  for index in indices:
   for requested in (4,16,64,'all'):
    start=0 if requested=='all' else max(0,index-requested+1);notes=[dict(n) for n in line['notes'][start:index+1]];assert all(n['start_beat']+n['duration_beats']<=limit for n in notes);payload=dict(project=dict(version=1,tempo=80,numerator=line['meter'][0],denominator=line['meter'][1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=notes)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(notes,line['meter']);cases.append(dict(id=f"{line['line']}:{index}:{requested}",line_index=line_index,line=line['line'],work=line['work'],split=line['split'],source_index=index,window_start=start,requested_history=requested,actual_history=len(notes),prefix_sha256=fingerprint(notes),current_onset=notes[-1]['start_beat'],native_project_limit=limit))
 protocol=dict(date='2026-11-20',candidate_sha256=sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz'),models=models,cases=cases,steps=24,probe_sha256=sha(ROOT/'training/native_continuation_probe.py'),design='Freeze all model hashes and source-based quartile roster before inference. Nine existing MIDI lines, no new data or Arban. Select eligible source indices>=3with24real future notes inside native64bar limit, then source-order quartiles. Requested4/16/64/all; cap naturally, preserve original absolute timestamps for all paired windows, no window-dependent origin/time-head confound. Raw cache argmax with full-rebuild crosschecks at0/7/15/23. Record all stops, pitch patterns, overlap, rhythm-class variety and timing-head disagreement. No source futures are passed to generation or used as aesthetic labels.',limits='TRAINlines and historical Grieg development reused, not blind. Window variants/capped duplicates correlated. Candidate relative-input research engines, not installed GUI or Mac latency. API input cap4096beats differs from output/frontend64bars; evaluate native output contract by meter, not a universal256beats. Prior4/4synthetic probes remain valid, earlier real-prefix256beat checks are not the general native limit.',optimizer_updates=0,installed=False,promoted=False)
 pp=ROOT/'training/reports/studio-long-context-v212-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 folder=ROOT/'training/research-archives/studio-long-context-v212';folder.mkdir(exist_ok=True);runs=[]
 for spec in models:
  name=f"{spec['label']}-{spec['seed']}";out=folder/f'{name}.json.gz'
  if out.exists():runs.append(json.loads(gzip.decompress(out.read_bytes())));continue
  v=spec['vocab'];model=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);model.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);model.eval();results=[]
  with torch.inference_mode():
   for case in cases:
    line=lines[case['line_index']];notes=line['notes'][case['window_start']:case['source_index']+1];assert fingerprint(notes)==case['prefix_sha256'];result=probe(model,notes,line['meter'],v);results.append(dict(case=case['id'],requested_history=case['requested_history'],actual_history=case['actual_history'],split=case['split'],**result))
  run=dict(label=spec['label'],seed=spec['seed'],checkpoint_sha256=spec['sha256'],protocol_sha256=sha(pp),cases=results);out.write_bytes(gzip.compress(json.dumps(run,separators=(',',':')).encode(),mtime=0));runs.append(run);print('FINISHED',name,len(results),'cases',flush=True)
 summary=[]
 for run in runs:
  for history in (4,16,64,'all'):
   rows=[x for x in run['cases'] if x['requested_history']==history];summary.append(dict(label=run['label'],seed=run['seed'],requested_history=history,cases=len(rows),complete24=sum(x['complete24'] for x in rows),flags={k:sum(x[k] for x in rows) for k in ('same4','same8','alternating8','constant_interval8','same_direction12')},cases_with_overlap=sum(x['overlap_events']>0 for x in rows),cases_with_one_duration_class=sum(x['duration_class_count']==1 for x in rows),cases_with_one_onset_class=sum(x['onset_class_count']==1 for x in rows),timing_head_disagreements=sum(x['timing_head_disagreements'] for x in rows),cache_argmax_mismatches=sum(x['cache_argmax_mismatches'] for x in rows),max_cache_logit_error=max(x['max_cache_logit_error'] for x in rows),stops=dict(Counter(x['stop'] for x in rows))))
 report=dict(complete=True,protocol_sha256=sha(pp),new_optimizer_updates=0,models=len(runs),cases_per_model=len(cases),actual_history_over32_cases=sum(x['actual_history']>32 for run in runs for x in run['cases']),actual_history_over32_unique_windows=len({x['prefix_sha256'] for x in cases if x['actual_history']>32}),summary=summary,trace_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(folder.glob('*.json.gz'))},music_quality_verified=False,promoted=False,installed=False,reserved_model_queries=0,scope='Expanded source-conditioned regression evidence, no promotion or changed historical acceptance gates. Zero flags is not musicality, and real authored source scales/repeats can be valid. Timing disagreement is descriptive, not a source of repaired notes.');rp.write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',len(runs)*len(cases),'case-model probes;0updates',flush=True)
if __name__=='__main__':main()
