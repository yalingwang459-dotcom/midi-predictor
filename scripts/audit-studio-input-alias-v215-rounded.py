#!/usr/bin/env python3
"""Fingerprint-only tolerance check; never round model inputs or source notes."""
import hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history
from training.midi_observation import midi_note_history,runtime_window_notes

def main():
 torch.set_num_threads(1);source=ROOT/'training/reports/studio-input-alias-v215.json';audit=json.loads(source.read_text());p=json.loads((ROOT/'training/reports/studio-input-alias-v215-protocol.json').read_text());v=json.loads((ROOT/'training/reports/studio-repertoire-v206-protocol.json').read_text())['vocab'];path=ROOT/p['models'][0]['path'];assert sha(path)==p['models'][0]['sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();old,_,_=load_candidates(ROOT);results=[]
 with torch.inference_mode():
  for length in (1,4,8,16):
   counts=defaultdict(Counter)
   for line in old:
    for i,t in enumerate(line['targets']):
     notes,_=runtime_window_notes(line['notes'],i,length,line['meter']);prepared=prepare_history(midi_note_history(notes,line['meter']));x=m.embed(prepared['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(prepared['visible']);a=x.numpy().round(6);a[a==0]=0.;key=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest();counts[key][t['pitch_interval']]+=1
   n=sum(sum(c.values()) for c in counts.values());results.append(dict(requested_history=length,distinct_rounded_inputs=len(counts),positions=n,empirical_majority_fit_ceiling=sum(max(c.values()) for c in counts.values())/n))
 out=dict(exact_audit_sha256=sha(source),round_decimals=6,results=results,new_optimizer_updates=0,scope='Post-audit robustness check on signatures only, including signed-zero normalization. Actual model inputs, notes and labels remain untouched. Tolerance groups are descriptive, not assertions of exact functional identity, population bounds or aesthetic labels.');(ROOT/'training/reports/studio-input-alias-v215-rounded.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
