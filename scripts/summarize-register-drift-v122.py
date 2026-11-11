#!/usr/bin/env python3
"""All fixed cases; descriptive drift counts, no fitted cutoff or selection."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_rollout_diagnostics import diagnose

def flags(d):
 return dict(same24=d['longest_same_pitch_run']>=24,cycles24=any(c['maximum_full_repetitions']*c['period_attacks']>=24 for c in d['pitch_cycles']),stepwise24=d['longest_stepwise_same_direction_notes']>=24)
def aggregate(cases,selector):
 ds=[selector(c) for c in cases];return {key:sum(flags(d)[key] for d in ds) for key in ['same24','cycles24','stepwise24']}
def main():
 path=ROOT/'training/reports/register-drift-v122-traces.json';r=json.loads(path.read_text());out=[]
 for arm in r['results']:
  cases=arm['cases'];item=dict(seed=arm['seed'],variant=arm['variant'],n=len(cases),native96=aggregate(cases,lambda c:c['native']['diagnostics']),native32=aggregate(cases,lambda c:diagnose(c['native']['events'][:32])),pre_boundary=aggregate(cases,lambda c:c['native']['pre_boundary_diagnostics']),source_timing_scaffold32=aggregate(cases,lambda c:c['scaffold_diagnostics']),true_source32=aggregate(cases,lambda c:c['source_future_diagnostics']),native_bound_cases=sum(c['native']['first_boundary_step'] is not None for c in cases),native_outside_train_cases=sum(c['native']['first_outside_train_step'] is not None for c in cases),physical_mask_changed_mode_cases=sum(any(s['physical_mask_changed_mode'] for s in c['native']['steps']) for c in cases),physical_mask_changed_mode_steps=sum(s['physical_mask_changed_mode'] for c in cases for s in c['native']['steps']),scaffold_bound_cases=sum(any(e['pitch'] in (0,127) for e in c['source_timing_scaffold']) for c in cases),native32_scaffold_pitch_sequences_differ=sum([e['pitch'] for e in c['native']['events'][:32]]!=[e['pitch'] for e in c['source_timing_scaffold']] for c in cases),source_fed_correct=sum(p==t['pitch'] for c in cases for p,t in zip(c['source_fed_pointwise_modes'],c['source_future'])),source_fed_total=32*len(cases),case_boundary_steps=[c['native']['first_boundary_step'] for c in cases]);out.append(item);print(arm['seed'],arm['variant'],json.dumps({k:v for k,v in item.items() if k not in ['seed','variant','case_boundary_steps']}))
 (ROOT/'training/reports/register-drift-v122-summary.json').write_text(json.dumps(dict(traces_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),results=out,limits='Read-only reused regression. Privileged source rhythm is not deployable prediction; source-fed modes are not free continuations. Truncation before first physical boundary is diagnostic, never runtime stopping. No fitted thresholds, training or model promotion.',optimizer_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
