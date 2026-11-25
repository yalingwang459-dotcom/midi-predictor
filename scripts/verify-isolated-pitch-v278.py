"""Initial parity, functional timing isolation and native-cache causality checks."""
import sys,json,copy
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.isolated_pitch_model import IsolatedPitchModel,isolated_queries
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history

torch.set_num_threads(1);v=json.loads((ROOT/'training/reports/studio-lieder-v276-protocol.json').read_text())['vocab'];base=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);base.load_state_dict(torch.load(ROOT/'training/research-archives/studio-lieder-v276/expanded-17-1024.pt',weights_only=False)['model']);base.eval();model=IsolatedPitchModel(base).eval();notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate([60,62,64,64,64,64,65])];hs=[midi_note_history(notes[:i+1],[4,4]) for i in range(len(notes))];prepared=[prepare_history(h) for h in hs]
with torch.no_grad():
 initial=query_histories(base,prepared);actual=isolated_queries(model,prepared);assert all(torch.equal(a,b) for a,b in zip(initial,actual))
 model.pitch.rnn.weight_ih_l0.add_(.01);model.pitch.pitch.weight.mul_(.9);changed=isolated_queries(model,prepared);assert all(torch.equal(a,b) for a,b in zip(initial[1:],changed[1:]));assert not torch.equal(initial[0],changed[0])
 cache,z=model.cache_init(hs[0]);maxerror=0.
 for i,h in enumerate(hs):
  if i:cache,z=model.cache_advance(cache,h[-1])
  _,full=model.cache_init(h)
  for a,b in zip(z,full):maxerror=max(maxerror,float((a.softmax(-1)-b.softmax(-1)).abs().max()));assert torch.equal(a.argmax(-1),b.argmax(-1))
 assert maxerror<2e-5
 # Explicit edit of the previously visible rectangle follows the same cache contract.
 cache,_=model.cache_init(hs[0]);cache,z=model.cache_advance(cache,hs[1][-1],observed_previous_duration='1')
 edited=[dict(hs[1][0],known_duration_quarters='1',visible_local_duration_quarters='1'),hs[1][1]];_,full=model.cache_init(edited)
 assert all(torch.allclose(a,b,atol=2e-5,rtol=2e-5) for a,b in zip(z,full))
 # A query before the future must not depend on mutated future pitches.
 from training.persistent_attack_memory import completed_features
 from training.visible_current_note import visible_vector
 h=hs[-1];sequence=completed_features(h);visible=torch.tensor([visible_vector(e) for e in h]);a=model.queries(sequence,[3],visible);future=[dict(e,pitch=1) if i>3 else e for i,e in enumerate(h)];b=model.queries(completed_features(future),[3],visible);assert all(torch.equal(x,y) for x,y in zip(a,b))
assert all(not p.requires_grad for p in model.rhythm.parameters());model.train();assert not model.rhythm.training
out=dict(initial_all5heads_bit_exact=True,independent_pitch_encoder_and_embeddings=True,rhythm_function_unchanged_after_pitch_parameters_modified=True,native_cache_probability_error=maxerror,previous_note_duration_edit_consistent=True,future_query_invariant=True,frozen_branch_stays_eval=True,optimizer_updates=0)
(ROOT/'training/reports/studio-isolated-pitch-v278-tests.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
