#!/usr/bin/env python3
"""True-source histories and self-fed cycles kept separate; no generated gold labels."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import TimelineAttackModel

def cycles(p):
 return [j for j in range(len(p)-7) if len(set(p[j:j+8]))==2 and all(p[k]==p[k-2] for k in range(j+2,j+8))]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('train173audit',ROOT/'scripts/train-timeline-comparison-v173.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);rows,vocab,deltas,events,trace,timeline,old,batches=h.data();source=[e['pitch'] for e in timeline];true=[r['target']['pitch'] for r in rows];contexts=[i for i in range(2,851) if source[i]==source[i-2] and source[i]!=source[i-1]];extend=[i for i in contexts if true[i]==source[i-1]];exit_ids=[i for i in contexts if true[i]!=source[i-1]];results=[];raw=[]
 for arm in ('written','timeline'):
  for seed in (17,29):
   path=ROOT/f'training/research-archives/timeline-comparison-v173/{arm}-{seed}-256.pt';model=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval()
   with torch.no_grad():
    z=model(batches[arm]);pred=z[0].argmax(-1).tolist();absolute=[v-127+source[i] for i,v in enumerate(pred)];wait=z[3].argmax(-1).tolist()
   source_records=[dict(index=i,current=source[i],true_next=true[i],predicted_next=absolute[i],target_interval=true[i]-source[i],predicted_interval=absolute[i]-source[i]) for i in range(851)];raw.append(dict(arm=arm,seed=seed,source_records=source_records))
   feedback_path=path.parent/f'{arm}-{seed}-feedback.json.gz';feedback=json.loads(gzip.decompress(feedback_path.read_bytes()));onsets=[];initial=[]
   for case in feedback:
    p=[e['pitch'] for e in case['events']];starts=cycles(p);onsets.append(dict(candidate_index=case['candidate_index'],first_cycle_start=starts[0] if starts else None,cycle_window_count=len(starts),first_cycle_pitches=p[starts[0]:starts[0]+8] if starts else []))
    # Only initial decision has the original supervised source history. No later
    # generated state is paired with the original score's successor as gold.
    idx=case['candidate_index'];initial.append(dict(candidate_index=idx,first_pitch_correct=bool(p and p[0]==true[idx])))
   repeat=[i for i in range(851) if true[i]==source[i]];pause=[i for i,r in enumerate(rows) if r['target_timing'] is not None and r['target_timing']['intervening_notated_silence_quarters']!='0'];positive_wait={j for j,w in enumerate(vocab['waits']) if w!='0'}
   results.append(dict(arm=arm,seed=seed,checkpoint_sha256=h.sha(path),true_history_pitch_correct=sum(p==t for p,t in zip(absolute,true)),true_history_predicted_semitone_steps=sum(abs(p-source[i])==1 for i,p in enumerate(absolute)),true_history_predicted_repeat=sum(p==source[i] for i,p in enumerate(absolute)),observed_ABA_contexts=len(contexts),genuine_cycle_extensions=len(extend),genuine_cycle_exits=len(exit_ids),genuine_extensions_retained=sum(absolute[i]==true[i] for i in extend),exits_exact_pitch=sum(absolute[i]==true[i] for i in exit_ids),exits_wrongly_returning_B=sum(absolute[i]==source[i-1] for i in exit_ids),true_repeat_positions=len(repeat),true_repeats_retained=sum(absolute[i]==true[i] for i in repeat),true_positive_silence_positions=len(pause),true_silences_detected=sum(wait[i] in positive_wait for i in pause),initial_teacher_history_checks=initial,free_cycle_onsets=onsets))
 folder=ROOT/'training/research-archives/two-pitch-v174';folder.mkdir(exist_ok=True);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/'true-source-decisions.json.gz').write_bytes(blob);report=dict(date='2026-11-14',source_attacks=852,source_positions=851,source_true_semitone_steps=sum(abs(true[i]-source[i])==1 for i in range(851)),source_true_repeats=sum(true[i]==source[i] for i in range(851)),source_cycle8_window_count=len(cycles(source)),source_ABA_contexts=contexts,source_genuine_cycle_extensions=extend,source_genuine_cycle_exits=exit_ids,results=results,raw_sha256=hashlib.sha256(blob).hexdigest(),optimizer_updates=0,installed=False,promoted=False,limits='Same single TRAIN work diagnostics only. ABA→B can be legitimate; no ban. No original successor labels assigned to generated/diverged histories. Conditional results and temporal association do not establish a unique causal mechanism.')
 h.write(ROOT/'training/reports/two-pitch-v174.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
