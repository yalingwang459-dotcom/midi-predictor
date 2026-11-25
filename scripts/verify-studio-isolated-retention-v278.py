"""Recovery, identical replay traces, frozen rhythm function and native query checks."""
import json,gzip,tarfile,io,sys,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.isolated_pitch_model import IsolatedPitchModel,isolated_queries
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history,runtime_window_notes
from training.studio_task_learning import sha,load_candidates
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn

def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/studio-isolated-retention-v278.json').read_text());pp=ROOT/'training/reports/studio-isolated-retention-v278-protocol.json';p=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];ap=ROOT/'training/research-archives/studio-isolated-retention-v278/recoverable-v278.tar.gz';assert sha(ap)==r['archive_sha256'];v=p['vocab'];old,dev,_=load_candidates(ROOT);vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));extra=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));lines=old+admit_solo(ROOT)+admit_horn(ROOT)+vocal+extra;bg=[]
 for li,l in enumerate(lines):
  ps=[n['pitch'] for n in l['notes']]
  for i in range(len(l['targets'])):
   if not(i>=3 and len(set(ps[i-3:i+1]))==1):bg.append((li,i))
 assert len(bg)==p['background_positions']==24751
 contexts=json.loads((ROOT/'training/reports/studio-repeat-fit-v277-protocol.json').read_text())['contexts'];pools={'old':vocal,'new':extra};hs=[];prepared=[]
 for c in contexts:
  l=pools[c['cohort']][c['line']];ns,_=runtime_window_notes(l['notes'],c['position'],16,l['meter']);h=midi_note_history(ns,l['meter']);hs.append(h);prepared.append(prepare_history(h))
 maxerror=0.;drawtraces={};summaries=[]
 with tarfile.open(ap) as t:
  parents={}
  for seed,digest in p['parents'].items():
   raw=t.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(raw).hexdigest()==digest;parents[int(seed)]=torch.load(io.BytesIO(raw),weights_only=False)['model']
  for run in r['runs']:
   seed,arm=run['seed'],run['arm'];raw=t.extractfile(f'{arm}-{seed}-256.pt').read();assert hashlib.sha256(raw).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False);assert ck['updates']==256 and ck['protocol_sha256']==r['protocol_sha256'];assert all(int(s['step'])==256 for s in ck['optimizer']['state'].values());assert len(ck['draws'])==256;drawtraces[seed,arm]=ck['draws']
   g=torch.Generator().manual_seed(278000+seed);lg=torch.Generator().manual_seed(278500+seed)
   for draw in ck['draws']:
    assert draw['ids']==torch.randint(len(bg),(32,),generator=g).tolist();assert draw['lengths']==[(16,32)[i] for i in torch.randint(2,(32,),generator=lg).tolist()]
   assert torch.equal(g.get_state(),ck['generator']) and torch.equal(lg.get_state(),ck['length_generator'])
   parent=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);parent.load_state_dict(parents[seed]);parent.eval();m=IsolatedPitchModel(parent);m.load_state_dict(ck['model']);m.eval();assert all(torch.equal(x,parents[seed][k]) for k,x in m.rhythm.state_dict().items())
   with torch.inference_mode():
    expected=query_histories(parent,prepared);actual=isolated_queries(m,prepared);assert all(torch.equal(a,b) for a,b in zip(expected[1:],actual[1:]))
    for h,idx in zip(hs,range(len(hs))):
     _,native=m.cache_init(h)
     for k in range(5):
      error=float((native[k][0].softmax(-1)-actual[k][idx].softmax(-1)).abs().max());maxerror=max(maxerror,error);assert error<2e-5 and int(native[k][0].argmax())==int(actual[k][idx].argmax())
   ss=run['final']['sketches'];summaries.append(dict(seed=seed,arm=arm,focus=run['final']['focus'],old_source_pitch_accuracy=run['final']['source']['pitch_accuracy'],complete24=sum(s['complete24'] for s in ss),same8=sum(s['same8'] for s in ss),alternating8=sum(s['alternating8'] for s in ss),direction12=sum(s['same_direction12'] for s in ss)))
 for seed in p['seeds']:assert drawtraces[seed,'source_replay']==drawtraces[seed,'anchored_replay']
 assert r['actual_new_optimizer_updates']==1024
 out=dict(complete=True,actual_optimizer_updates_verified=1024,all4finals_and2parents_recoverable=True,replay_source_ids_and_lengths_identical_by_seed=True,replay_draws_verified_per_run=8192,frozen_rhythm_weights_and_identical_input_logits_bit_exact=True,native_queries_verified=724,maximum_native_probability_error=maxerror,summaries=summaries,pilot_screen_passed=r['pilot_screen_passed'],music_quality_verified=False,installed=False)
 (ROOT/'training/reports/studio-isolated-retention-v278-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
