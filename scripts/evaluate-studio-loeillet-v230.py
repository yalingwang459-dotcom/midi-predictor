#!/usr/bin/env python3
"""Source-frozen short/long real-context matrix under native meter-specific bounds."""
import gzip,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.relative_midi_model import RelativeMidiModel
from training.repertoire_midi_trial import admit_repertoire
from training.native_continuation_probe import probe,project_limit
from training.midi_observation import midi_note_history
from training.research_note_backend import prepare_history

def fingerprint(notes):return hashlib.sha256(json.dumps(notes,separators=(',',':')).encode()).hexdigest()
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-loeillet-evaluation-v230.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0new model evaluations or updates');return
 lines=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()));assert len(lines)==4;models=[]
 for label,folder,arm,updates in [('control','studio-repertoire-v206','old_only',512),('projected','studio-gradient-projection-v223','projected',512)]:
  report=json.loads((ROOT/f'training/reports/{folder}.json').read_text());vocab=json.loads((ROOT/f'training/reports/{folder}-protocol.json').read_text())['vocab']
  for seed in (17,29):
   run=next(x for x in report['runs'] if x['seed']==seed and x['arm']==arm);path=ROOT/f'training/research-archives/{folder}/{arm}-{seed}-{updates}.pt';assert sha(path)==run['checkpoint_sha256'];models.append(dict(label=label,seed=seed,path=str(path.relative_to(ROOT)),sha256=sha(path),vocab=vocab))
 cases=[]
 for line_index,line in enumerate(lines):
  limit=project_limit(line['meter']);eligible=[i for i in range(3,len(line['notes'])-24) if line['notes'][i+24]['start_beat']+line['notes'][i+24]['duration_beats']<=limit]
  if not eligible:continue
  indices=sorted({eligible[(len(eligible)-1)*q//4] for q in (1,2,3)})
  for index in indices:
   for requested in (4,16,'all'):
    start=0 if requested=='all' else max(0,index-requested+1);notes=[dict(n) for n in line['notes'][start:index+1]];assert all(n['start_beat']+n['duration_beats']<=limit for n in notes);payload=dict(project=dict(version=1,tempo=80,numerator=line['meter'][0],denominator=line['meter'][1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=notes)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(notes,line['meter']);cases.append(dict(id=f"{line['line']}:{index}:{requested}",line_index=line_index,line=line['line'],work=line['work'],split=line['split'],source_index=index,window_start=start,requested_history=requested,actual_history=len(notes),prefix_sha256=fingerprint(notes),current_onset=notes[-1]['start_beat'],native_project_limit=limit))
 protocol=dict(date='2026-11-21',candidate_sha256=sha(ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz'),models=models,cases=cases,steps=24,probe_sha256=sha(ROOT/'training/native_continuation_probe.py'),lineage_report_sha256=sha(ROOT/'training/reports/studio-diagnostic-sources-v229.json'),design='Freeze all four existing v206control/v223projected final hashes and source quartile prefixes BEFORE any Loeillet model queries. Whole4movement Loeillet work, histories4/16/all with original timestamps. Raw24accept native meter-specific64bar decoder, no repairs or retry selection. No weights, vocab or hyperparameters changed. Dataset first exposed to model evaluation here; later work MUST treat it as reused. These frozen failed candidates cannot be promoted by this result or by overriding previous fixed gates.',limits='One accompanied trio flute part, not four independent works or unaccompanied solo listening gold. Finite historical source audit, not exhaustive binary ancestry proof or certified blind test. No tune/train admission. Source futures only establish eligible prefixes, never generation or unique correctness labels. No Mac latency or aesthetic certification.',optimizer_updates=0,installed=False,promoted=False)
 pp=ROOT/'training/reports/studio-loeillet-evaluation-v230-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 folder=ROOT/'training/research-archives/studio-loeillet-evaluation-v230';folder.mkdir(exist_ok=True);runs=[]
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
  for history in (4,16,'all'):
   rows=[x for x in run['cases'] if x['requested_history']==history];summary.append(dict(label=run['label'],seed=run['seed'],requested_history=history,cases=len(rows),complete24=sum(x['complete24'] for x in rows),flags={k:sum(x[k] for x in rows) for k in ('same4','same8','alternating8','constant_interval8','same_direction12')},cases_with_overlap=sum(x['overlap_events']>0 for x in rows),cases_with_one_duration_class=sum(x['duration_class_count']==1 for x in rows),cases_with_one_onset_class=sum(x['onset_class_count']==1 for x in rows),timing_head_disagreements=sum(x['timing_head_disagreements'] for x in rows),cache_argmax_mismatches=sum(x['cache_argmax_mismatches'] for x in rows),max_cache_logit_error=max(x['max_cache_logit_error'] for x in rows),stops=dict(Counter(x['stop'] for x in rows))))
 report=dict(complete=True,protocol_sha256=sha(pp),new_optimizer_updates=0,models=len(runs),cases_per_model=len(cases),actual_history_over32_cases=sum(x['actual_history']>32 for run in runs for x in run['cases']),actual_history_over32_unique_windows=len({x['prefix_sha256'] for x in cases if x['actual_history']>32}),summary=summary,trace_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(folder.glob('*.json.gz'))},music_quality_verified=False,promoted=False,installed=False,arban_reserved_model_queries=0,loeillet_case_model_probes=len(runs)*len(cases),loeillet_raw_next_event_queries=sum(len(x['raw']) for run in runs for x in run['cases']),scope='First frozen Loeillet research evaluation, finite provenance screen; now reused evaluation material, NOT training. One accompanied work; no blind/aesthetic or promotion claim. Arban unopened.');rp.write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',len(runs)*len(cases),'case-model probes;0updates',flush=True)
if __name__=='__main__':main()
