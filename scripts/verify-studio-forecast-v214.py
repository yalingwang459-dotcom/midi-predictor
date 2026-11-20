#!/usr/bin/env python3
"""Restore forecast trial states and independently verify supervision and gates."""
import io,json,sys,tarfile,hashlib,math
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates,make_vocab,prepare_line,source_scores,sketch_rollouts
from training.repertoire_midi_trial import admit_repertoire,expand_parent_heads
from training.forecast_midi_model import ForecastMidiModel,expand_forecast_parent
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-forecast-v214.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-forecast-v214-protocol.json';p=json.loads(pp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];ordinary_path=ROOT/'training/reports/studio-repertoire-v206.json';assert sha(ordinary_path)==p['ordinary_control_sha256'];ordinary=json.loads(ordinary_path.read_text());assert sha(ROOT/'training/reports/studio-event-support-v213-audit.json')==p['event_audit_sha256'];archive=ROOT/'training/research-archives/studio-forecast-v214/recoverable-v214.tar.gz';assert sha(archive)==r['archive_sha256'];old,dev,_=load_candidates(ROOT);new,_=admit_repertoire(ROOT);oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab'];v=p['vocab'];assert make_vocab(oldv,old+new)==v
 for line in old+new:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[];gens={};parents={}
 with tarfile.open(archive) as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parents[seed]=torch.load(io.BytesIO(data),weights_only=False)['model']
  for run in r['runs']:
   data=f.extractfile(f"{run['arm']}-{run['seed']}-512.pt").read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==512 and ck['protocol_sha256']==sha(pp) and ck['conditioned']==(run['arm']=='conditioned');assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert all(x['gradient_norm']>0 for x in ck['curve']);gens[(run['seed'],run['arm'])]=ck['generator'];m=ForecastMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),ck['conditioned']);m.load_state_dict(ck['model']);m.eval();assert sum(t.numel() for t in m.parameters())==run['parameter_count'];assert source_scores(m,old)==run['final']['source'];assert source_scores(m,new)==run['final']['new_source'];assert sketch_rollouts(m,cases,v)==run['final']['sketches']
   with torch.inference_mode():
    for length in (4,16):
     forecast=[];actual=[];changes=0
     for i in range(len(dev['targets'])):
      notes,_=runtime_window_notes(dev['notes'],i,length,dev['meter']);cache,_=m.cache_init(midi_note_history(notes,dev['meter']));raw=super(ForecastMidiModel,m).cache_query(cache);events=m.event_logits(raw);uniform=torch.ones_like(raw[5])/255@m.forecast_embedding;counter=[raw[k]+head(uniform) for k,head in enumerate(m.forecast_readouts)];changes+=int(events[0].argmax()!=counter[0].argmax())
      if i+8<len(dev['notes']):forecast.append(raw[5][0]);actual.append(dev['notes'][i+8]['pitch']-dev['notes'][i]['pitch']+127)
     z=torch.stack(forecast);truth=torch.tensor(actual);record=next(x for x in run['mechanism']['development'] if x['history_length']==length);assert len(truth)==record['forecast_positions'];assert math.isclose(float((z.argmax(-1)==truth).float().mean()),record['forecast_pitch_accuracy'],abs_tol=1e-7);assert math.isclose(float(torch.nn.functional.cross_entropy(z,truth)),record['forecast_CE'],abs_tol=1e-5);assert changes==record['next_pitch_modes_different_from_uniform_branch']
   verified.append(dict(seed=run['seed'],arm=run['arm'],updates=512,scores_and_all_sketches_reproduced=True,forecast_mechanism_recomputed_from_individual_caches=True))
 expected=[]
 for seed in p['seeds']:
  state=None;expanded=expand_parent_heads(parents[seed],oldv,v);parent=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);parent.load_state_dict(expanded);parent.eval();parent_cases=sketch_rollouts(parent,cases,v);ordinary_ck=torch.load(ROOT/f'training/research-archives/studio-repertoire-v206/old_only-{seed}-512.pt',weights_only=False)
  for active in (False,True):
   torch.manual_seed(214000+seed);m=ForecastMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),active);m.load_state_dict(expand_forecast_parent(expanded,m));m.eval()
   if state is None:state={k:x.clone() for k,x in m.state_dict().items()}
   else:assert all(torch.equal(x,state[k]) for k,x in m.state_dict().items())
   assert sketch_rollouts(m,cases,v)==parent_cases
  assert torch.equal(gens[(seed,'constant_prior')],gens[(seed,'conditioned')]) and torch.equal(gens[(seed,'conditioned')],ordinary_ck['generator']);a=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='constant_prior');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='conditioned');ref=next(x for x in ordinary['runs'] if x['seed']==seed and x['arm']=='old_only');g=dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),ordinary=evaluate_gate(ref,b,p['gates']),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']));assert g==next(x for x in r['per_seed'] if x['seed']==seed);expected.append(g)
 passed=all(all(x[key]['pilot_effective'] for key in ('matched','parent','ordinary')) and x['no_direction_or_constant_interval'] for x in expected);assert passed==r['pilot_screen_passed'];assert len(r['runs'])==4 and r['reserved_model_queries']==0
 out=dict(actual_optimizer_updates_verified=2048,archive_hashes_optimizer_counts_initial_functions_source_generators_mechanisms_and_gates_verified=True,runs=verified,trainer_sha256=sha(ROOT/'scripts/train-studio-forecast-v214.py'),model_sha256=sha(ROOT/'training/forecast_midi_model.py'),pilot_screen_passed=passed,music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-forecast-v214-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
