"""Matched source CE versus natural-prefix contrast, research only."""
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
from training.source_prefix_contrast import source_prefix_contrast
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
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-prefix-contrast-v258.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete; zero new updates');return
 old,dev,_=load_candidates(ROOT);solo=admit_solo(ROOT);horn=admit_horn(ROOT);new=solo+horn;base=json.loads((ROOT/'training/reports/studio-repeat-run-v255-protocol.json').read_text());oldv=base['vocab'];v=make_vocab(oldv,old+new);folder=ROOT/'training/research-archives/studio-prefix-contrast-v258';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-prefix-contrast-v258-protocol.json';parents={str(s):ROOT/f'training/research-archives/studio-repeat-run-v255/zero_cue-{s}-256.pt' for s in (17,29)};pair_source=json.loads((ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json').read_text());pair_contexts=pair_source['contexts'];pairs=pair_source['pairs'];assert len(pairs)==66;pools=[source_pools(old),source_pools(new)];horn_pools={k:[(li,i) for li in range(len(solo),len(new)) for i in pools[1][li][k]] for k in KINDS};assert all(horn_pools[k] for k in KINDS)
 p=dict(date='2026-11-24',seeds=[17,29],arms=['source_ce','paired_contrast'],updates_per_run=256,batch_size=64,learning_rate=.001,vocab=v,gates=base['gates'],parents={s:sha(path) for s,path in parents.items()},prefix_pair_protocol_sha256=sha(ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json'),prefix_pair_report_sha256=sha(ROOT/'training/reports/studio-prefix-pairs-v257.json'),contrast_weight=.1,horn_verification_sha256=sha(ROOT/'training/reports/studio-horn-spans-v251-verification.json'),horn_candidate_sha256=sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz'),admission_sha256=sha(ROOT/'training/reports/studio-solo-flute-v240-admission.json'),data_sha256=[sha(ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz'),sha(ROOT/'training/research-archives/studio-solo-flute-v239/candidates.json.gz')],pools=pools,horn_collection_pools=horn_pools,solo_line_count=len(solo),design='Both arms start same v255zero-cue parent perseed, same shapes/parameters/raw decoder/no count cue.256updates,batch64,freshAdamW0.001clip1. Common base60source draws from populated horn replay with new258000/258500/258900+seed streams. Add TWOuniform-with-replacement draws from all66frozen v257natural prefix pairs perupdate via259700+seed RNG. Botharms add same four real16-note histories/actual successor labels to sourceCE, exit then continue order, no joined histories, fake successors or listener-preference labels. Paired-contrast ONLYadds0.1mean softplus(logodds_repeat_exit-logodds_repeat_continue); repeat logodds=repeat_logit-logsumexp(allchangedpitchlogits). This ranks actual source continuation versus actual exit conditioning without choosing changedpitch or imposing repetition count. All66pairs, including already correctly ranked pairs, retained; only inputs/source labels select pairs. Botharms identical exposure/optimizerbudget, no resampling/teachercontinuation/relabeling/output repair or hidden source ID. Source comparison is one composers observed relationship, not assertion all alternative music is wrong.',acceptance='Bothseeds pass unchanged generic gates versus source_ce final and own initial parent, no direction12/constant8 fixed sketches. Fixedfinal256,no checkpoint/seed selection. Separately audit all62true repeat contexts and unchanged F5prefix1/4/12; source exit ANDcontinuation retention required for considering a future candidate. Source pair ranking/source accuracy alone not musicality, no installer/promotion without broader blind and listening/hardware evidence.',limits='Historically TRAIN-exposed CC-BY-SA3Kopprasch technical collection, written-time ordinary spans11304targets; research only, not commercial or aesthetic approval. Genuine four-note repetition support62positions concentrated in studies40/43, not broad coverage. Botharms shared TRAIN-only timing vocabulary, old logits semantics retained with newweights0bias-8.119reused Grieg dev/12reused prefixes not blind. Initial parent remains separate retention reference.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 for line in old+new+[dev]:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 for seed in p['seeds']:
  parent=torch.load(parents[str(seed)],weights_only=False)['model']
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(neutral_parent(expand_parent_heads(parent,oldv,v)));m.eval();initial=dict(source=source_scores(m,old),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));opt=torch.optim.AdamW(m.parameters(),lr=.001);counts=Counter();curve=[];pg=torch.Generator().manual_seed(259700+seed);pair_counts=Counter()
   for step,(rows,draws,states) in enumerate(batches(old,new,seed+3000,256)):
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
    m.train();opt.zero_grad();z=query_histories(m,prepared);b={k:torch.cat([x[k] for x in labels]) for k in labels[0]};base_loss=onset_attack_loss(z,b);contrast=source_prefix_contrast(z[0][-4:]);loss=base_loss+(.1*contrast if arm=='paired_contrast' else 0.)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm),source_loss=float(base_loss.detach()),contrast_loss=float(contrast.detach())));print(arm,seed,curve[-1],flush=True)
   m.eval();final=dict(source=source_scores(m,old),new_source=source_scores(m,new),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v));checkpoint=folder/f'{arm}-{seed}-256.pt';torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),generator=states[0],new_generator=states[1],replay_generator=states[2],pair_generator=pg.get_state(),updates=256,protocol_sha256=sha(pp)),checkpoint);run=dict(arm=arm,seed=seed,new_updates=256,initial=initial,final=final,curve=curve,sample_counts=dict(counts),pair_exposure_counts=dict(pair_counts),checkpoint_sha256=sha(checkpoint));write(result,run);runs.append(run);print('FINISHED',arm,seed,flush=True)
 results=[]
 for seed in p['seeds']:
  a=next(x for x in runs if x['seed']==seed and x['arm']=='source_ce');b=next(x for x in runs if x['seed']==seed and x['arm']=='paired_contrast');results.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches'])))
 archive=folder/'recoverable-v258.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed,path in parents.items():f.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-256.pt";f.add(path,arcname=path.name)
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant'] for x in results);write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,per_seed=results,new_optimizer_updates=1024,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE',accepted,flush=True)
if __name__=='__main__':main()
