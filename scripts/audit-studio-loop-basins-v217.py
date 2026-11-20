"""Read-only first-pattern onset and local-edit sensitivity, never a decoder fix."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,flags,sketch_rollouts
from training.native_continuation_probe import probe
from training.wider_relative_midi_model import WiderRelativeMidiModel

def first_patterns(pitches):
 found={}
 for n in range(1,len(pitches)+1):
  for kind,active in flags(pitches[:n]).items():
   if active and kind not in found:
    width={'same4':4,'same8':8,'alternating8':8,'constant_interval8':9,'same_direction12':13}[kind]
    found[kind]=dict(completed_at=n,start=n-width,pattern=pitches[n-width:n])
 return found

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-capacity-v216';r=json.loads((ROOT/'training/reports/studio-capacity-v216.json').read_text());v=json.loads((ROOT/'training/reports/studio-capacity-v216-protocol.json').read_text())['vocab'];cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];pp=ROOT/'training/reports/studio-loop-basins-v217-protocol.json'
 protocol=dict(date='2026-11-20',parent_report_sha256=sha(ROOT/'training/reports/studio-capacity-v216.json'),models=[dict(seed=x['seed'],arm=x['arm'],sha256=x['checkpoint_sha256']) for x in r['runs']],design='Read-only raw native64bar continuation of all12 frozen prefixes in each of four fixed final models. Locate first completion and start of each mechanical pattern in generated notes. For every flagged case, branch immediately before earliest pattern begins: edit only the last observed pitch by -2,-1,+1,+2 semitones, plus unchanged replay. Generate24 raw notes per branch with no forced endpoints or repair. Counterfactual edits are diagnostic, NOT proposed runtime modifications or desired labels. Repeated notes and scalar runs can be musically valid; flags are fixed regression proxies, not listening judgments.',new_optimizer_updates=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[]
 with torch.no_grad():
  for run in r['runs']:
   path=folder/f"{run['arm']}-{run['seed']}-1024.pt";assert sha(path)==run['checkpoint_sha256'];m=WiderRelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),192 if run['arm']=='large' else 48);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
   for case,old in zip(cases,run['final']['sketches']):
    prefix=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(case['pitches'])];base=probe(m,prefix,[4,4],v,check_steps=tuple(range(24)));assert base['pitches']==old['pitches'];patterns=first_patterns(base['pitches']);row=dict(seed=run['seed'],arm=run['arm'],case=case['name'],base=base,first_patterns=patterns,branches=[])
    if patterns:
     start=min(x['start'] for x in patterns.values());observed=prefix+base['events'][:start]
     for delta in (0,-2,-1,1,2):
      branch=[dict(n) for n in observed];branch[-1]['pitch']+=delta
      if not 0<=branch[-1]['pitch']<=127:continue
      out=probe(m,branch,[4,4],v,check_steps=tuple(range(24)))
      if delta==0:assert out['pitches'][:24-start]==base['pitches'][start:]
      row['branches'].append(dict(edited_last_pitch_by=delta,observed_count=len(branch),result=out,first_patterns=first_patterns(out['pitches'])))
    results.append(row)
 summary=[]
 for run in r['runs']:
  rows=[x for x in results if x['seed']==run['seed'] and x['arm']==run['arm']];bad=[x for x in rows if x['first_patterns']];branches=[b for x in bad for b in x['branches'] if b['edited_last_pitch_by']];summary.append(dict(seed=run['seed'],arm=run['arm'],flagged_base_cases=len(bad),perturbed_branches=len(branches),perturbed_branches_with_any_flag=sum(bool(b['first_patterns']) for b in branches),earliest_pattern_starts=[min(q['start'] for q in x['first_patterns'].values()) for x in bad]))
 report=dict(complete=True,protocol_sha256=sha(pp),results=results,summary=summary,new_optimizer_updates=0,all_baseline_rollouts_reproduced=True,all_unchanged_branches_reproduced=True,cache_argmax_mismatches=sum(x['base']['cache_argmax_mismatches']+sum(b['result']['cache_argmax_mismatches'] for b in x['branches']) for x in results),interpretation='Sensitivity to a one/two-semitone edit does not establish a training cause or musical superiority. Generated histories have no unique gold next-note labels. Do not train against borrowed source futures after divergence.',music_quality_verified=False,promoted=False,installed=False)
 (ROOT/'training/reports/studio-loop-basins-v217.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary));assert report['cache_argmax_mismatches']==0
if __name__=='__main__':main()
