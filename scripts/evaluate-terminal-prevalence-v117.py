#!/usr/bin/env python3
"""Measure END recall, false stops, raw repetition and completion coverage together."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.learned_score_end import LearnedEndModel,end_metrics,rollout
from training.register_written_attack import evaluate

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);fresh=module('fresh113','scripts/evaluate-future-attacks-v113.py');rows,roster,views,timings,states=fresh.prepare();train=module('train117','scripts/train-terminal-prevalence-v117.py');file=ROOT/'training/reports/terminal-prevalence-v117-training.json';prior=json.loads(file.read_text());assert prior['complete'];p=prior['protocol']['base_protocol'];ds,ws=p['durations'],p['waits'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};results=[]
 for arm in prior['results']:
  path=ROOT/arm['weight_path'];assert sha(path)==arm['weight_sha256'];m=LearnedEndModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));metrics=evaluate(m,rows,list(range(len(rows))),views,dv,wv);cont=end_metrics(m,views);domains={d:end_metrics(m,[views[i] for i,r in enumerate(rows) if r['domain']==d]) for d in sorted({r['domain'] for r in rows})};rolls=[]
  for enabled in [False,True]:
   cases=[dict(roster_index=k,**rollout(m,rows[r['record_index']],timings[r['record_index']],states[r['record_index']],ds,ws,enabled,96)) for k,r in enumerate(roster)];short=[dict(roster_index=c['roster_index'],events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None,end_probabilities=c['end_probabilities'][:32]) for c in cases];rolls.append(dict(end_enabled=enabled,summary96=train.stats(cases),summary32=train.stats(short),cases96=cases,cases32=short));print(arm['seed'],arm['variant'],'END',enabled,rolls[-1]['summary96'],flush=True)
  assert sha(path)==arm['weight_sha256'];results.append(dict(seed=arm['seed'],variant=arm['variant'],source_metrics=metrics,source_continue=cont,source_continue_domains=domains,rollouts=rolls))
 report=dict(training_report_sha256=sha(file),results=results,all_fixed_finals=True,optimizer_updates=0,installed=False,music_quality_verified=False,limits='Reserved regression reused, not untouched evidence. At least32actual source attacks remain for every prefix; report all zero/short outputs, no deleting stopped cases. Source-fed continuation false positives are separate from ending recall. Fixed argmax only; no threshold or loss tuning from results.');(ROOT/'training/reports/terminal-prevalence-v117-regression.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
