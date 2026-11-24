"""Matched zero versus causal visible-run input cue, research only."""
import json,sys,tarfile
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,make_vocab,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.repertoire_midi_trial import expand_parent_heads
from training.quartet_span_trial import work_index,locate
from training.midi_observation import runtime_window_notes,midi_note_history
from training.relative_midi_model import RelativeMidiModel
from training.repeat_run_midi_model import RepeatRunMidiModel,neutral_parent
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate
from training.source_pattern_transitions import source_pools,select_position,KINDS

def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def batches(old,new,seed,steps):
 """Common base draws across arms; replay selection draws on separate generator."""
 g=torch.Generator().manual_seed(255000+seed);ng=torch.Generator().manual_seed(255500+seed);rg=torch.Generator().manual_seed(255900+seed);works={}
 for i,l in enumerate(old):works.setdefault(l['work'],[]).append(i)
 index=work_index(new);names=sorted(index)
 for step in range(steps):
  rows=[]
  for wi,work in enumerate(sorted(works)):
   choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(old[li]['targets']),(9,),generator=g).tolist();lens=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(9,),generator=g).tolist()]
   for j,(i,length) in enumerate(zip(ids,lens)):rows.append((0,li,i,length,(step*5+wi)*3+j if j<3 else None))
  for j in range(15):
   work=names[int(torch.randint(len(names),(1,),generator=ng))];entry=index[work];pos=int(torch.randint(entry['ends'][-1],(1,),generator=ng));li,i=locate(entry,pos);length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=ng))];rows.append((1,li,i,length,step*5+j if j<5 else None))
  # Constant draws independent of missing pools, context length or arm.
  draws=torch.randint(2**31-1,(60,),generator=rg).tolist();yield rows,draws,(g.get_state(),ng.get_state(),rg.get_state())
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-repeat-run-v255.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete; zero new updates');return
 old,dev,_=load_candidates(ROOT);solo=admit_solo(ROOT);horn=admit_horn(ROOT);new=solo+horn;base=json.loads((ROOT/'training/reports/studio-horn-replay-v252-protocol.json').read_text());oldv=base['vocab'];v=make_vocab(oldv,old+new);folder=ROOT/'training/research-archives/studio-repeat-run-v255';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-repeat-run-v255-protocol.json';parents={str(s):ROOT/f'training/research-archives/studio-horn-replay-v252/balanced-{s}-256.pt' for s in (17,29)};pools=[source_pools(old),source_pools(new)];horn_pools={k:[(li,i) for li in range(len(solo),len(new)) for i in pools[1][li][k]] for k in KINDS};assert all(horn_pools[k] for k in KINDS)
 p=dict(date='2026-11-24',seeds=[17,29],arms=['zero_cue','run_cue'],updates_per_run=256,batch_size=60,learning_rate=.001,vocab=v,gates=base['gates'],parents={s:sha(path) for s,path in parents.items()},context_audit_sha256=sha(ROOT/'training/reports/studio-repeat-context-v254.json'),horn_verification_sha256=sha(ROOT/'training/reports/studio-horn-spans-v251-verification.json'),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),admission_sha256=sha(ROOT/'training/reports/studio-solo-flute-v240-admission.json'),data_sha256=[sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz'),sha(ROOT/'training/research-archives/studio-solo-flute-v239/candidates.json.gz')],pools=pools,horn_collection_pools=horn_pools,solo_line_count=len(solo),design='Both arms start same v252balanced parent perseed. Zero previously unused RNNinput column35 in BOTHarms: preserves initial parent outputs because parent always inputs0there. Same parameter shapes, all other weights copied, source sampler/loss/decoder,256updates,batch60,freshAdamW0.001clip1. Both arms use SAME populated horn replay scheme, common new255000/255500/255900+seed RNGstreams. Zero-cue always inputs0; run-cue inputs log(visible consecutive same-pitch attacks)/log33 in column35. Derived only from causal OBSERVED SUFFIX; no whole-source count when suffix begins later, work ID, future ending or repetition cap. Count is deterministic from existing history and adds NOinformation, only possible optimization aid. Cached inference increments same visible run and resets at pitch/role change; no postprocessing. Related v204contour/progress failed; this is narrower same-family trial, not novel cure. Both candidate and control keep exact legitimate source labels and identical replay draws.',acceptance='Both seeds must pass unchanged generic gates versus uniform final and own initial parent, no direction12/constant8 frozen cases. Fixedfinal256, no seed/checkpoint choice. Source transition accuracy diagnostic is fidelity to one score, not musical acceptance; no installer or promotion from this pilot. If failed, archive and reject, not rerun same command until a lucky draw.',limits='Historically TRAIN-exposed CC-BY-SA3Kopprasch technical collection, written-time ordinary spans11304targets; research only, not commercial or aesthetic approval. Genuine four-note repetition support62positions concentrated in studies40/43, not broad coverage. Botharms shared TRAIN-only timing vocabulary, old logits semantics retained with newweights0bias-8.119reused Grieg dev/12reused prefixes not blind. Initial parent remains separate retention reference.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 for line in old+new+[dev]:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 for seed in p['seeds']:
  parent=torch.load(parents[str(seed)],weights_only=False)['model']
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);m=RepeatRunMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),arm=='run_cue');m.load_state_dict(neutral_parent(expand_parent_heads(parent,oldv,v)));m.eval();initial=dict(source=source_scores(m,old),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));opt=torch.optim.AdamW(m.parameters(),lr=.001);counts=Counter();curve=[]
   for step,(rows,draws,states) in enumerate(batches(old,new,seed,256)):
    prepared=[];labels=[]
    for j,(pool,li,i,length,slot) in enumerate(rows):
     if pool==1 and li>=len(solo) and slot is not None:
      if length>=4:
       kind=KINDS[slot%4];choices=horn_pools[kind];li,i=choices[draws[j]%len(choices)];counts[kind]+=1
      else:counts['short_context_kept']+=1
     else:counts['base_uniform']+=1
     lines=(old,new)[pool];key=(pool,li,i,length)
     if key not in cache:
      notes,_=runtime_window_notes(lines[li]['notes'],i,length,lines[li]['meter']);cache[key]=prepare_history(midi_note_history(notes,lines[li]['meter']))
     prepared.append(cache[key]);labels.append(labels_for(lines[li],[i]))
    m.train();opt.zero_grad();z=query_histories(m,prepared);b={k:torch.cat([x[k] for x in labels]) for k in labels[0]};loss=onset_attack_loss(z,b)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
   m.eval();final=dict(source=source_scores(m,old),new_source=source_scores(m,new),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));checkpoint=folder/f'{arm}-{seed}-256.pt';torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),generator=states[0],new_generator=states[1],replay_generator=states[2],updates=256,protocol_sha256=sha(pp)),checkpoint);run=dict(arm=arm,seed=seed,new_updates=256,initial=initial,final=final,curve=curve,sample_counts=dict(counts),checkpoint_sha256=sha(checkpoint));write(result,run);runs.append(run);print('FINISHED',arm,seed,flush=True)
 results=[]
 for seed in p['seeds']:
  a=next(x for x in runs if x['seed']==seed and x['arm']=='zero_cue');b=next(x for x in runs if x['seed']==seed and x['arm']=='run_cue');results.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches'])))
 archive=folder/'recoverable-v255.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed,path in parents.items():f.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-256.pt";f.add(path,arcname=path.name)
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant'] for x in results);write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,per_seed=results,new_optimizer_updates=1024,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE',accepted,flush=True)
if __name__=='__main__':main()
