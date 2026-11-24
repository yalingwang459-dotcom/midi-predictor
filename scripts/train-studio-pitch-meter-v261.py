"""Matched two-encoder direct pitch-meter information ablation, research only."""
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
from training.repeat_run_midi_model import neutral_parent
from training.pitch_meter_split import PitchMeterSplitModel,split_parent,split_query_histories
from training.batched_midi_queries import prepare_history
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate
from training.source_pattern_transitions import source_pools,select_position,KINDS

def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def batches(old,new,seed,steps):
 """Common base draws across arms; replay selection draws on separate generator."""
 g=torch.Generator().manual_seed(261000+seed);ng=torch.Generator().manual_seed(261500+seed);rg=torch.Generator().manual_seed(261900+seed);works={}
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
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-pitch-meter-v261.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete; zero new updates');return
 old,dev,_=load_candidates(ROOT);solo=admit_solo(ROOT);horn=admit_horn(ROOT);new=solo+horn;base=json.loads((ROOT/'training/reports/studio-prefix-contrast-v258-protocol.json').read_text());oldv=base['vocab'];v=make_vocab(oldv,old+new);folder=ROOT/'training/research-archives/studio-pitch-meter-v261';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-pitch-meter-v261-protocol.json';parents={str(s):ROOT/f'training/research-archives/studio-prefix-contrast-v258/source_ce-{s}-256.pt' for s in (17,29)};pair_source=json.loads((ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json').read_text());pair_contexts=pair_source['contexts'];pairs=pair_source['pairs'];assert len(pairs)==66;pools=[source_pools(old),source_pools(new)];horn_pools={k:[(li,i) for li in range(len(solo),len(new)) for i in pools[1][li][k]] for k in KINDS};assert all(horn_pools[k] for k in KINDS)
 p=dict(date='2026-11-24',seeds=[17,29],arms=['full_meter','pitch_blind'],updates_per_run=256,batch_size=64,learning_rate=.001,vocab=v,gates=base['gates'],parents={s:sha(path) for s,path in parents.items()},prefix_pair_protocol_sha256=sha(ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json'),prefix_pair_report_sha256=sha(ROOT/'training/reports/studio-prefix-pairs-v257.json'),timing_audit_sha256=sha(ROOT/'training/reports/studio-timing-feedback-v260.json'),horn_verification_sha256=sha(ROOT/'training/reports/studio-horn-spans-v251-verification.json'),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),admission_sha256=sha(ROOT/'training/reports/studio-solo-flute-v240-admission.json'),data_sha256=[sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz'),sha(ROOT/'training/research-archives/studio-solo-flute-v239/candidates.json.gz')],pools=pools,horn_collection_pools=horn_pools,solo_line_count=len(solo),design='Both arms have matched twoGRU48encoders sharing existing embeddings/heads: timing encoder sees full36features, pitch encoder supplies pitch head0and either sees full36(full_meter)or masks ONLYmeter/phase columns26:31(pitch_blind). Durations/delta/roles/pitches retained in both encoders. Same parent v258source_ce perseed; timing encoder/heads copied exactly. New pitch encoder copied parentRNNwith meter input columns zeroed in BOTHarms, so initial arms exactly equal and timing heads preserve original parent. Initial pitch behavior changes versus original parent; separate original-parent gate required. Controls can relearn meter weights; blind meter-column gradients remain zero. Same64actual source queries/base60plus4real paired histories, sourceCEonly/no contrastloss,256updates,batch64,freshAdamW0.001clip1, common261000/261500/261900and262700+seed streams. Bothcapacity/data/exposure/initialweights matched, no output note changes, reroll, range/repeatmask or forced meter. Direct pitch-meter invariance is STRUCTURALinformation removal, not learned musicality or proof meter is irrelevant. No capacity/decoder-caused gains inferred versus unmatched single-encoder parent.',acceptance='BOTHseeds must pass unchanged generic gates versus full_meter final ANDown common initial ANDoriginal single-encoder parent, with zero direction12/constant8fixed sketches. Fixedfinal256; no seed/checkpoint selection. All62true repeat contexts and originalF5prefixes later examined, fullvisible counts retained. No installer/promotion or musicality claim from structural invariance or sourcefit alone.',limits='Historically TRAIN-exposed CC-BY-SA3Kopprasch technical collection, written-time ordinary spans11304targets; research only, not commercial or aesthetic approval. Genuine four-note repetition support62positions concentrated in studies40/43, not broad coverage. Botharms shared TRAIN-only timing vocabulary, old logits semantics retained with newweights0bias-8.119reused Grieg dev/12reused prefixes not blind. Initial parent remains separate retention reference.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 for line in old+new+[dev]:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 for seed in p['seeds']:
  parent=torch.load(parents[str(seed)],weights_only=False)['model'];original=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);original.load_state_dict(parent);original.eval();original_scores=dict(source=source_scores(original,old),development=dev_scores(original,dev),sketches=sketch_rollouts(original,cases,v))
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);m=PitchMeterSplitModel(len(v['durations']),len(v['waits']),len(v['deltas']),arm=='pitch_blind');m.load_state_dict(split_parent(expand_parent_heads(parent,oldv,v)));m.eval();initial=dict(source=source_scores(m,old),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));opt=torch.optim.AdamW(m.parameters(),lr=.001);counts=Counter();curve=[];pg=torch.Generator().manual_seed(262700+seed);pair_counts=Counter()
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
    pair_ids=torch.randint(len(pairs),(2,),generator=pg).tolist()
    for pair_id in pair_ids:
     pair_counts[pair_id]+=1
     for field in ('exit_context','continue_context'):
      ctx=pair_contexts[pairs[pair_id][field]];li=len(solo)+ctx['source_line_index'];i=ctx['source_position'];length=16;key=(1,li,i,length)
      if key not in cache:
       notes,_=runtime_window_notes(new[li]['notes'],i,length,new[li]['meter']);cache[key]=prepare_history(midi_note_history(notes,new[li]['meter']))
      prepared.append(cache[key]);labels.append(labels_for(new[li],[i]));counts['matched_source_pair']+=1
    assert len(prepared)==64
    m.train();opt.zero_grad();z=split_query_histories(m,prepared);b={k:torch.cat([x[k] for x in labels]) for k in labels[0]};base_loss=onset_attack_loss(z,b);loss=base_loss
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm),source_loss=float(base_loss.detach())));print(arm,seed,curve[-1],flush=True)
   m.eval();final=dict(source=source_scores(m,old),new_source=source_scores(m,new),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));checkpoint=folder/f'{arm}-{seed}-256.pt';torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),generator=states[0],new_generator=states[1],replay_generator=states[2],pair_generator=pg.get_state(),updates=256,protocol_sha256=sha(pp)),checkpoint);run=dict(arm=arm,seed=seed,new_updates=256,original_parent=original_scores,initial=initial,final=final,curve=curve,sample_counts=dict(counts),pair_exposure_counts=dict(pair_counts),checkpoint_sha256=sha(checkpoint));write(result,run);runs.append(run);print('FINISHED',arm,seed,flush=True)
 results=[]
 for seed in p['seeds']:
  a=next(x for x in runs if x['seed']==seed and x['arm']=='full_meter');b=next(x for x in runs if x['seed']==seed and x['arm']=='pitch_blind');results.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),original_parent=evaluate_gate(dict(final=b['original_parent']),b,p['gates']),no_direction_or_constant=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches'])))
 archive=folder/'recoverable-v261.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed,path in parents.items():f.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-256.pt";f.add(path,arcname=path.name)
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['original_parent']['pilot_effective'] and x['no_direction_or_constant'] for x in results);write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,per_seed=results,new_optimizer_updates=1024,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE',accepted,flush=True)
if __name__=='__main__':main()
