#!/usr/bin/env python3
"""Distinguish repeat probability from top1 choice and self-fed attractors. No fit."""
import importlib.util,json,math,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.capacity_note_model import CapacityNoteModel
from training.indexed_note_data import IndexedNotes
from training.interval_note_model import unpack
from training.temporal_note_model import features
ROOT=Path(__file__).resolve().parent.parent

@torch.inference_mode()
def observed(m,idx,ids):
 values=[]
 for k in range(0,len(ids),128):
  selected=ids[k:k+128];x,y,*_=idx.batch(selected);p=m(x)[0].softmax(-1)
  for j,i in enumerate(selected):values.append(dict(index=i,probability=float(p[j,127]),top1_repeat=int(p[j].argmax())==127,actual_repeat=int(y[j,0])==127))
 bins=[]
 for n in range(10):
  group=[a for a in values if min(9,int(a['probability']*10))==n]
  if group:bins.append(dict(lower=n/10,count=len(group),mean_probability=statistics.mean(a['probability'] for a in group),actual_repeat_rate=statistics.mean(a['actual_repeat'] for a in group)))
 return dict(examples=len(values),mean_repeat_probability=statistics.mean(a['probability'] for a in values),actual_repeat_rate=statistics.mean(a['actual_repeat'] for a in values),top1_repeat_rate=statistics.mean(a['top1_repeat'] for a in values),binary_repeat_brier=statistics.mean((a['probability']-a['actual_repeat'])**2 for a in values),probability_bins=bins)

@torch.inference_mode()
def trace(m,row):
 notes,_=unpack(row);ts=[list(t) for t in row['observed_timing']];made=[]
 for step in range(24):
  z=m(torch.tensor([features(notes,ts,64)]));p=z[0][0].softmax(-1);top=int(p.argmax());pitch=notes[-1][2]+top-127;gap=int(z[1][0,:49].argmax());duration=1+int(z[2][0,1:97].argmax());velocity=min(127,int(z[3].argmax())*8+4)
  made.append(dict(step=step+1,pitch=pitch,repeat_probability=float(p[127]),top1_repeat=top==127,entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),gap=gap,duration=duration))
  mid,phase=ts[-1];n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4];ts.append([mid,(phase+notes[-1][3]+gap)%(n*96//d)]);notes.append((notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,velocity))
 return made

def main():
 torch.set_num_threads(1);folder=ROOT/'training/data/repertoire-cleared-personal-v45';manifest=json.loads((folder/'manifest.json').read_text());idx=IndexedNotes(folder/'validation.jsonl',manifest['files']['validation.jsonl']);ids=[i for i,a in enumerate(idx.meta) if a[2]==1];prompts=json.loads((ROOT/'training/runs/expanded-repertoire-v46/frozen-prompts.json').read_text());runs=[]
 for seed in (42,43,44):
  for arm in ('control','expanded'):
   path=ROOT/f'training/runs/expanded-repertoire-v46/{seed}-{arm}.pt';state=torch.load(path,weights_only=True);m=CapacityNoteModel(160);m.load_state_dict(state['model'],strict=True);m.eval();obs=observed(m,idx,ids);traces=[dict(composition=a['composition'],style=a['style'],steps=trace(m,idx.row(a['index']))) for a in prompts]
   flat=[t for t in traces if len({s['pitch'] for s in t['steps']})==1];probs=[s['repeat_probability'] for t in flat for s in t['steps'][1:]]
   result=dict(seed=seed,arm=arm,observed_one_note_context=obs,full24_same_cases=len(flat),flat_tail_repeat_probability_mean=statistics.mean(probs) if probs else None,flat_tail_top1_repeat_with_probability_below_half=sum(v<.5 for v in probs),flat_tail_transitions=len(probs),traces=traces);runs.append(result);print(json.dumps({k:v for k,v in result.items() if k not in ('traces','observed_one_note_context')}|dict(observed=obs)),flush=True)
 report=dict(runs=runs,optimizer_updates=0,new_test_sealed=True,installed_in_desktop=False,scope='Post-hoc diagnostic on reused validation, not new generalization evidence. Mean probability/frequency agreement is not full conditional calibration; bins are descriptive. Self-fed history has no observed expert target: never infer an acceptable next pitch there from the original future. No output rule or sampler is installed.')
 (ROOT/'training/reports/repeat-probability-v47-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
