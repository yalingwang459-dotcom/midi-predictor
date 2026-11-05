#!/usr/bin/env python3
"""Engineering validation only: same raw model distribution, stable one-note API."""
import sys,json,hashlib,time,statistics,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.causal_event_model import CausalEventModel
from training.stable_event_proposal import propose
from training.motif_plan import next_phase
from training.path_cycle_audit import block_cycle_summary
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/stable-proposal-v73';out.mkdir(exist_ok=False);file=ROOT/'training/weights/research/direct-contiguous-v71-epoch2.safetensors';sha=hashlib.sha256(file.read_bytes()).hexdigest();assert sha=='d961b03bbfe60d4a9412cd90469a11bba816b7fb6596b568b655842798dca841';model=CausalEventModel(160);model.load_state_dict(load_file(str(file)));model.eval();roster=json.loads((ROOT/'training/runs/causal-events-v69/frozen-evaluation.json').read_text())['roster'];design=dict(seeds=[0,1,2],weight_sha256=sha,contexts=[r['id'] for r in roster],steps=96,optimizer_updates=0);(out/'frozen-design.json').write_text(json.dumps(design,indent=2));s=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-melodic-stagnation.py');audit=importlib.util.module_from_spec(s);s.loader.exec_module(audit);results=[];latency=[]
 for seed in (0,1,2):
  cases=[]
  for r in roster:
   notes=[tuple(n) for n in r['notes']];timing=[list(t) for t in r['timing']];events=[]
   for step in range(96):
    start=time.perf_counter();n,e=propose(model,notes,timing,seed);latency.append((time.perf_counter()-start)*1000)
    if step in (0,95):assert (n,e)==propose(model,notes,timing,seed)
    gap=n[0]-notes[-1][0]-notes[-1][3];timing.append(next_phase(notes[-1],timing[-1],gap));notes.append(n);events.append(n)
   cases.append(dict(id=r['id'],events=events,metrics=audit.metrics(events),cycles=block_cycle_summary(r['notes'][-1],events),same24=any(len({n[2] for n in events[i:i+24]})==1 for i in range(73))))
  result=dict(seed=seed,same24=sum(c['same24'] for c in cases),cycle3=sum(any(x['maximum_cycles']>=3 for x in c['cycles']) for c in cases),summary=audit.aggregate([c['metrics'] for c in cases]),cases=cases);results.append(result);print(json.dumps({k:v for k,v in result.items() if k!='cases'}),flush=True)
 assert hashlib.sha256(file.read_bytes()).hexdigest()==sha;report=dict(optimizer_updates=0,weights_unchanged=True,weight_sha256=sha,results=results,identical_request_does_not_advance=True,latency_linux_ms=dict(median=statistics.median(latency),p95=sorted(latency)[int(.95*(len(latency)-1))]),installed=False,minimum_mac_verified=False,music_quality_verified=False,scope='Research API only. Hashes all observed events for stable RNG; neural model reads last64notes only. Natural categorical draws from trained model, no repeat ban or musical reweighting. Different deterministic random-stream construction than v72; not training improvement or universal no-loop guarantee. No preview or promotion.');(ROOT/'training/reports/stable-proposal-v73-verification.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
