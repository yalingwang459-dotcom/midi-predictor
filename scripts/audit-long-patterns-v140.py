#!/usr/bin/env python3
"""Posthoc wider recurrence checks; preserve original2..8assay and all cases."""
import gzip,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_rollout_diagnostics import repetitions

def patterns(events):
 pitches=[e['pitch'] for e in events]
 interval_rhythm=[(b['pitch']-a['pitch'],b['role'],b['written_duration_quarters'],b['wait_quarters']) for a,b in zip(events,events[1:])]
 rhythms=[(e['role'],e['written_duration_quarters'],e['wait_quarters']) for e in events]
 run=best=0;previous=None
 for r in rhythms:run=run+1 if r==previous else 1;best=max(best,run);previous=r
 def cycles(seq):return [dict(period=p,maximum_full_repetitions=n,covered_elements=p*n) for p in range(1,33) if (n:=repetitions(seq,p))>=3 and p*n>=24]
 return dict(pitch_cycles_up_to32=cycles(pitches),interval_rhythm_cycles_up_to32=cycles(interval_rhythm),longest_identical_role_duration_wait_run=best)

def main():
 r=json.loads((ROOT/'training/reports/context-suffix-v140-training.json').read_text());assert r['complete'];coldmanifest=json.loads((ROOT/'training/reports/work-contour-v139-cold.json').read_text());raw=gzip.decompress((ROOT/coldmanifest['archive_path']).read_bytes());assert hashlib.sha256(raw).hexdigest()==coldmanifest['uncompressed_sha256'];cold=json.loads(raw);sources=[]
 parent=json.loads((ROOT/r['protocol']['reference_path']).read_text())
 for a in parent['results']:
  if a['variant']=='wide':sources.append((a['seed'],'full_control',512,'existing_context',a['curve'][-1]['cases96']))
 for a in cold['results']:
  if a['cell']=='position':sources.append((a['seed'],'full_control',512,'single_note',a['cases']))
 for a in r['results']:
  for point in a['curve']:
   sources.append((a['seed'],'suffix_mixture',point['updates'],'existing_context',point['cases96']));sources.append((a['seed'],'suffix_mixture',point['updates'],'single_note',point['cold_cases96']))
 results=[];examples=[]
 for seed,variant,updates,domain,cases in sources:
  details=[dict(case_index=i,**({'start_pitch':c['start_pitch']} if 'start_pitch' in c else {}),**patterns(c['events'])) for i,c in enumerate(cases)]
  summary=dict(n=len(cases),pitch_cycle_up_to32_cases=sum(bool(d['pitch_cycles_up_to32']) for d in details),interval_rhythm_cycle_up_to32_cases=sum(bool(d['interval_rhythm_cycles_up_to32']) for d in details),fixed_rhythm24_cases=sum(d['longest_identical_role_duration_wait_run']>=24 for d in details))
  results.append(dict(seed=seed,variant=variant,updates=updates,domain=domain,summary=summary,details=details));print(seed,variant,updates,domain,summary,flush=True)
  if domain=='single_note' and variant=='suffix_mixture' and updates==512:
   case=next(c for c in cases if c['start_pitch']==77);examples.append(dict(seed=seed,start_pitch=77,first48pitches=[e['pitch'] for e in case['events'][:48]],**patterns(case['events'])))
 out=dict(scope='Exploratory posthoc wider recurrence, all new0/256/512points and matched full-context controls, no inference/training/selection. Original2..8pitch-cycle counts remain unchanged in primary reports. Here periods1..32require>=3full repetitions and>=24covered elements; interval/rhythm elements span generated attacks2..96. Long motifs and constant rhythms can be legitimate; flags are NOTmusicality/plagiarism labels, legal thresholds, source-match tests or runtime filters. Motivated by existing no-mechanical-motif goal and observed F5scale-shaped output; no promise that absence means music.',results=results,f5_examples=examples,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/context-suffix-v140-long-patterns.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
