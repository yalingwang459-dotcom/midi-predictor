#!/usr/bin/env python3
"""Compare exact finite-state recurrence and exposure-normalized timing conflicts."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.long_attack_window import window_batch
from training.past_duration_timeline import duration_history,append_duration_generated
from training.attack_state_audit import input_fingerprint

def state_key(history,window):
 end=Q(history[-1]['onset_quarters']);state=[]
 for e in history[-window:]:
  m=e['meter'];state.append([e['pitch'],e['role'],str(Q(e['onset_quarters'])-end),m,str(Q(e['bar_position_quarters'])%Q(m[0]*4,m[1])),e['known_duration_quarters']])
 return hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest()
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('audit178',ROOT/'scripts/train-long-window-v178.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,base,parent,rows,vocab,deltas,events,trace,full,batches=h.data();report=json.loads((ROOT/'training/reports/long-window-v178.json').read_text());summaries={};recurrences=[]
 for window in (64,128):
  runs=[r for r in report['results'] if r['window']==window];counts=Counter();transitions=0;actual_generated=0
  for run in runs:
   path=ROOT/f"training/research-archives/long-window-v178/window{window}-{run['seed']}-feedback.json.gz";assert parent.sha(path)==run['feedback_sha256'];raw=json.loads(gzip.decompress(path.read_bytes()))
   for case in raw:
    transitions+=max(0,len(case['events'])-1);actual_generated+=len(case['events']);index=case['candidate_index'];at=trace[rows[index]['source_current_index']];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=duration_history([e for e in events if key(e)<=key(at)]);seen={};pair=None
    for step,decision in enumerate(case['decisions']):
     fingerprint=(input_fingerprint(window_batch([history],window)),state_key(history,window))
     if fingerprint in seen:
      previous,classes=seen[fingerprint];assert classes==decision['raw_classes']
      if pair is None:pair=dict(previous=previous,current=step,period=step-previous)
     seen.setdefault(fingerprint,(step,decision['raw_classes']));candidate=decision.get('candidate')
     if candidate is None or candidate['onset_quarters'] is None:break
     history=append_duration_generated(history,candidate)
    recurrences.append(dict(window=window,seed=run['seed'],candidate_index=index,first_exact_input_and_state_repeat=pair))
   for k,v in run['feedback'].items():
    if k!='stops':counts[k]+=v
   counts['completed160']+=run['feedback']['stops'].get('horizon_completed',0);counts['invalid_stops']+=run['feedback']['stops'].get('invalid_raw_output',0)
  assert counts['generated_attacks']==actual_generated
  summaries[str(window)]=dict(counts,probes=20,generated_to_generated_transitions=transitions,overlap_rate=counts['overlaps']/transitions,silence_head_disagreement_rate=counts['silence_head_disagreements']/transitions,mean_train_pitch_accuracy=sum(r['curve'][-1]['source_fit_head_accuracy'][0] for r in runs)/2,exact_finite_state_repeat_cases=sum(x['first_exact_input_and_state_repeat'] is not None for x in recurrences if x['window']==window))
 result=dict(arms=summaries,finite_state_recurrences=recurrences,decision='NO_PROMOTION',optimizer_updates=0,scope='Same one TRAIN work and40reused160step probes; all early stops retained. Timing rates use observed generated-to-generated pairs; censoring still limits comparisons. Longer memory not a demonstrated musicality fix.')
 parent.write(ROOT/'training/reports/long-window-v178-summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
