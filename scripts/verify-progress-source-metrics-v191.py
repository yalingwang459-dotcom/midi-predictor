#!/usr/bin/env python3
"""Recompute exact pitch retention directly from source targets and final weights."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial189',ROOT/'scripts/train-observed-progress-v191.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);_,lines,vocab,deltas,_,_=m.data();writer=m.helper().helper().helper();folder=ROOT/'training/research-archives/observed-progress-v191';trial=json.loads((ROOT/'training/reports/observed-progress-v191.json').read_text());summary=json.loads((ROOT/'training/reports/observed-progress-v191-summary.json').read_text());checks=[]
 with torch.no_grad():
  for result in trial['results']:
   path=folder/f"{result['arm']}-{result['seed']}-2304.pt";assert writer.sha(path)==result['checkpoint_sha256'];model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),result['arm']=='observed_count');model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();counts=dict(non_aba_positions=0,non_aba_exact_pitch=0,real_exit_positions=0,real_exit_exact_pitch=0,real_exit_wrong_B=0,genuine_extension_positions=0,genuine_extension_exact_pitch=0)
   for line,metric in zip(lines,result['curve'][-1]['metrics']['source']):
    p=line['seq']['pitch'].tolist();z=model.queries(line['seq'],list(range(len(p))),line['metadata'])[0].argmax(-1).tolist();correct=0
    for i,relative in enumerate(z):
     pred=relative-127+p[i];actual=line['rows'][i]['target']['pitch'];hit=pred==actual;correct+=hit
     if i>=2 and p[i]==p[i-2] and p[i]!=p[i-1]:
      if actual==p[i-1]:counts['genuine_extension_positions']+=1;counts['genuine_extension_exact_pitch']+=hit
      else:counts['real_exit_positions']+=1;counts['real_exit_exact_pitch']+=hit;counts['real_exit_wrong_B']+=pred==p[i-1]
     else:counts['non_aba_positions']+=1;counts['non_aba_exact_pitch']+=hit
    assert abs(correct/len(p)-metric['pitch_accuracy'])<1e-6
   seed_index=[17,29].index(result['seed']);assert counts==summary['arms'][result['arm']]['source_final'][seed_index];checks.append(dict(seed=result['seed'],arm=result['arm'],direct_source_targets_checked=5265,**counts));print(checks[-1])
 writer.write(ROOT/'training/reports/observed-progress-source-v191-verification.json',dict(checks=checks,optimizer_updates=0,scope='Direct raw-source pitch targets and unchanged final weights, independent of deriving nonpool counts by subtraction. Not a listening score.'))
if __name__=='__main__':main()
