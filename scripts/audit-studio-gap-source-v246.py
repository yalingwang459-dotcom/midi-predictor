"""Score actual derived timing, never unused onset-head classification."""
import json,sys
from pathlib import Path
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,prepare_line,sha,short_query
from training.solo_flute_trial import admit_solo
from training.relative_midi_model import RelativeMidiModel

def score(z,line,v):
 n=len(line['targets']);current=torch.tensor([float(Q(e['visible_local_duration_quarters'])) for e in line['history'][:n]],dtype=torch.float64)
 wait=torch.tensor([float(Q(x)) for x in v['waits']],dtype=torch.float64)[z[3].argmax(-1)]
 actual=current+wait;truth=torch.tensor([float(Q(t['onset_delta_quarters'])) for t in line['targets']],dtype=torch.float64)
 delta=torch.tensor([float(Q(x)) for x in v['deltas']],dtype=torch.float64)[z[4].argmax(-1)]
 return dict(positions=n,gap_contract_correct=int(((actual-truth).abs()<1e-7).sum()),gap_contract_absolute_error=float((actual-truth).abs().sum()),legacy_delta_correct=int(((delta-truth).abs()<1e-7).sum()),legacy_delta_note='Dormant/untrained fifth head for gap_only; not its timing prediction')

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-gap-probability-v246-protocol.json';p=json.loads(pp.read_text());v=p['vocab'];old,dev,_=load_candidates(ROOT);new=admit_solo(ROOT)
 for l in old+new+[dev]:prepare_line(l,v)
 rows=[]
 with torch.inference_mode():
  for spec in p['models']:
   assert sha(ROOT/spec['path'])==spec['sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/spec['path'],weights_only=False)['model']);m.eval()
   for name,lines in [('old_train',old),('solo_train',new)]:
    scores=[score(m.queries(l['seq'],list(range(len(l['targets']))),l['metadata']),l,v) for l in lines];n=sum(x['positions'] for x in scores);rows.append(dict(seed=spec['seed'],arm=spec['arm'],scope=name,positions=n,gap_onset_accuracy=sum(x['gap_contract_correct'] for x in scores)/n,gap_onset_MAE=sum(x['gap_contract_absolute_error'] for x in scores)/n,legacy_delta_accuracy=sum(x['legacy_delta_correct'] for x in scores)/n))
   for length in (3,4):
    z=short_query(m,dev,list(range(len(dev['targets']))),[length]*len(dev['targets']));s=score(z,dev,v);rows.append(dict(seed=spec['seed'],arm=spec['arm'],scope=f'reused_development_length{length}',positions=s['positions'],gap_onset_accuracy=s['gap_contract_correct']/s['positions'],gap_onset_MAE=s['gap_contract_absolute_error']/s['positions'],legacy_delta_accuracy=s['legacy_delta_correct']/s['positions']))
 out=dict(complete=True,protocol_sha256=sha(pp),rows=rows,reserved_model_queries=0,optimizer_updates=0,music_quality_verified=False,note='Actual gap contract timing accuracy, reused sources/development, no blind evaluation. Unused fifth-head diagnostic never treated as actual timing. No training or model selection from these scores.')
 (ROOT/'training/reports/studio-gap-source-v246.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
