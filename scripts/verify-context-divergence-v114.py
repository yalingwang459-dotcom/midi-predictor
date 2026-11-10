#!/usr/bin/env python3
"""Independent TRAIN-tail reconstruction and cold conditional replay checks."""
import hashlib,json,sys,importlib.util
from collections import Counter
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.context_divergence_audit import describe_forward,probability_js,summarize
from training.register_written_attack import RegisterWrittenModel,rollout

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);s=importlib.util.spec_from_file_location('audit114',ROOT/'scripts/audit-context-divergence-v114.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);rows,train,views,support,fr,roster,fv,ft,fs,ds,ws=m.prepare();report=json.loads((ROOT/'training/reports/context-divergence-v114-audit.json').read_text());protocol=ROOT/'training/reports/context-divergence-v114-protocol.json';p=json.loads(protocol.read_text());assert report['protocol_sha256']==sha(protocol);assert p['training_report_sha256']==sha(ROOT/'training/reports/future-attacks-v113-training.json') and p['regression_report_sha256']==sha(ROOT/'training/reports/future-attacks-v113-reserved-regression.json');assert p['roster_sha256']==sha(ROOT/'training/evaluation-reserved/fresh-melodies-v112/roster.json');independent={k:Counter() for k in [2,4,8]}
 for i in train:
  pitches=[t['pitch'] for t in rows[i]['observed'] if t['pitch'] is not None];intervals=[b-a for a,b in zip(pitches,pitches[1:])]
  for k in independent:
   if len(intervals)>=k:independent[k][tuple(intervals[-k:])]+=1
 assert independent==support
 lookup={line:sorted([i for i,r in enumerate(fr) if r['source_line']==line],key=lambda i:fr[i]['source_target_event_index']) for line in {r['source_line'] for r in fr}};replays=[]
 for result in report['results']:
  spec=next(a for a in p['models'] if a['seed']==result['seed'] and a['variant']==result['variant']);file=ROOT/spec['weight_path'];assert sha(file)==spec['weight_sha256'];model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(load_file(str(file)));model.eval();cases=result['cases']
  assert summarize([x for c in cases for x in c['source_fed32']])==result['source_fed32'];assert summarize([x for c in cases for x in c['self_fed96'][:32]])==result['self_fed_first32'];assert summarize([x for c in cases for x in c['self_fed96'][64:]])==result['self_fed_last32']
  for k in [0,15,29]:
   i=roster[k]['record_index'];captured=[];probs=[]
   def observer(module,args,heads):
    info,prob=describe_forward(*args,heads,independent);captured.append(info);probs.append(prob)
   hook=model.register_forward_hook(observer)
   try:raw=rollout(model,fr[i],ft[i],fs[i],ds,ws,True,attacks=96)
   finally:hook.remove()
   assert captured==cases[k]['self_fed96'];line=lookup[fr[i]['source_line']];indices=line[line.index(i):line.index(i)+32];assert len(indices)==32
   with torch.no_grad():
    for step,j in enumerate(indices):
     x=torch.tensor([fv[j]]);n=torch.tensor([len(fv[j])]);heads=model(x,n);info,prob=describe_forward(x,n,heads,independent);assert info==cases[k]['source_fed32'][step];assert probability_js(probs[step],prob)==cases[k]['absolute_pitch_js_first32'][step]
   replays.append(dict(seed=result['seed'],variant=result['variant'],roster_index=k,self_conditionals=96,source_conditionals=32,exact=True))
  assert sha(file)==spec['weight_sha256']
 out=dict(all_checks_passed=True,train_interval_counts_independently_reconstructed=len(train),cold_replays=replays,cold_replay_count=len(replays),conditional_distributions_verified=128*len(replays),all_four_weight_hashes_verified=True,optimizer_updates=0,installed=False);(ROOT/'training/reports/context-divergence-v114-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(replays),128*len(replays))
if __name__=='__main__':main()
