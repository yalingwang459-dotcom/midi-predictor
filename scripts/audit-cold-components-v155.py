#!/usr/bin/env python3
"""Observe original core/residual logits without changing the actual prediction."""
import gzip,hashlib,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.register_written_attack import rollout,RegisterWrittenModel
from training.observed_meter import vector
from training.pitch_distribution_audit import trajectory_onsets,describe

def main():
 torch.set_num_threads(1);path=ROOT/'training/reports/source-context-expansion-v154-training.json';report=json.loads(path.read_text());protocol=json.loads((ROOT/'training/reports/source-context-expansion-v154-protocol.json').read_text());nd,nw=protocol['durations'],protocol['waits'];results=[]
 def state(z,anchor):
  logits=z[0][0].detach().clone();absolute=torch.arange(255)+anchor-127;logits[(absolute<0)|(absolute>127)]=-1e9;return describe(logits)
 for arm in report['results']:
  if arm['arm']!='source_voice_expansion':continue
  weights=ROOT/arm['checkpoints'][-1]['weight_path'];assert hashlib.sha256(weights.read_bytes()).hexdigest()==arm['checkpoints'][-1]['weight_sha256'];m=RelativePitchCodeModel(len(nd),len(nw),'wide');m.load_state_dict(load_file(str(weights)));m.eval();cases=[]
  for c in arm['cold_cases96']:
   trace=[]
   def observer(model,args,heads):
    x,n=args;anchor=round(float(x[0,int(n[0])-1,8])*127);core=RegisterWrittenModel.forward(model,x,n);residual=model.memory_logits(x,n);trace.append(dict(context_events=int(n[0]),anchor=anchor,core=state(core,anchor),residual=state(residual,anchor),combined=state(heads,anchor)))
   hook=m.register_forward_hook(observer);pitch=c['start_pitch'];out=rollout(m,dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96);hook.remove();assert out['events']==c['events'] and out['stopped']==c['stopped'];onsets=trajectory_onsets(out['events']);cases.append(dict(start_pitch=pitch,onsets=onsets,trace=trace))
  results.append(dict(seed=arm['seed'],cases=cases));print('AUDITED',arm['seed'],flush=True)
 folder=ROOT/'training/research-archives/cold-components-v155';folder.mkdir(exist_ok=False);raw=folder/'traces.json.gz';raw.write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0));summary=[]
 for r in results:
  selected=[c for c in r['cases'] if c['onsets']['first_same24_window_start'] is not None];states=[c['trace'][c['onsets']['first_same24_window_start']] for c in selected];summary.append(dict(seed=r['seed'],same24_cases=len(selected),onset_indices=[c['onsets']['first_same24_window_start'] for c in selected],core_repeat_modes=sum(s['core']['mode_interval']==0 for s in states),residual_repeat_modes=sum(s['residual']['mode_interval']==0 for s in states),combined_repeat_modes=sum(s['combined']['mode_interval']==0 for s in states),initial_components=[dict(start_pitch=c['start_pitch'],**c['trace'][0]) for c in r['cases']]))
 out=dict(parent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),archive=str(raw.relative_to(ROOT)),archive_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),native_cold96_exact_replays=30,summaries=summary,optimizer_updates=0,scope='Descriptive components of the same prediction, not independently deployed models or a causal proof. No gold successor assigned to synthetic context.',installed=False)
 (ROOT/'training/reports/cold-components-v155.json').write_text(json.dumps(out,indent=2)+'\n');print([(s['seed'],s['same24_cases'],s['onset_indices'],s['core_repeat_modes'],s['residual_repeat_modes'],s['combined_repeat_modes']) for s in summary])
if __name__=='__main__':main()
