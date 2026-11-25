"""Research-only isolated pitch learning, matched rehearsal with/without KL anchor."""
import json,gzip,sys,tarfile,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.isolated_pitch_model import IsolatedPitchModel,isolated_queries
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history,runtime_window_notes
from training.studio_task_learning import sha,load_candidates,prepare_line,source_scores,dev_scores,sketch_rollouts
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.studio_training_gate import evaluate_gate

def write(path,r):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(path)
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-isolated-retention-v278.json'
 if rp.exists():print('Frozen completed experiment,0 new updates');return
 old,dev,_=load_candidates(ROOT);vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));extra=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));legacy=old+admit_solo(ROOT)+admit_horn(ROOT)
 for line in vocal+extra:line['history']=midi_note_history(line['notes'],line['meter'])
 pools={'old':vocal,'new':extra};alllines=legacy+vocal+extra;oldtask=legacy+vocal;contextprotocol=ROOT/'training/reports/studio-repeat-fit-v277-protocol.json';focus=json.loads(contextprotocol.read_text())['contexts'];prepared=[]
 for c in focus:
  line=pools[c['cohort']][c['line']];ns,_=runtime_window_notes(line['notes'],c['position'],16,line['meter']);prepared.append(prepare_history(midi_note_history(ns,line['meter'])))
 truth=torch.tensor([c['target_interval']+127 for c in focus]);assert len(focus)==181;bg=[]
 for li,line in enumerate(alllines):
  ps=[n['pitch'] for n in line['notes']]
  for i in range(len(line['targets'])):
   if i>=3 and len(set(ps[i-3:i+1]))==1:continue
   bg.append((li,i))
 base=json.loads((ROOT/'training/reports/studio-lieder-v276-protocol.json').read_text());v=base['vocab'];parents={str(s):ROOT/f'training/research-archives/studio-lieder-v276/expanded-{s}-1024.pt' for s in (17,29)};folder=ROOT/'training/research-archives/studio-isolated-retention-v278';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-isolated-retention-v278-protocol.json'
 p=dict(date='2026-11-25',seeds=[17,29],arms=['source_replay','anchored_replay'],updates_per_run=256,focus_batch=181,background_batch=32,learning_rate=.001,parents={k:sha(path) for k,path in parents.items()},vocab=v,gates=base['gates'],focus_protocol_sha256=sha(contextprotocol),background_positions=len(bg),source_counts=dict(old_task=19332,added=5662),preflight_sha256=sha(ROOT/'training/reports/studio-isolated-pitch-v278-tests.json'),design='Both clone full frozen parent rhythm branch including embeddings, plus independent trainable embeddings/GRU/pitchhead. All5initial outputs match parent. Same181real focus16prefixes everyupdate plus32identical randomly sampled real source-background positions with16/32histories, excluding observed four-equal-pitch suffixes independent of target outcome. Pitch-only loss meanCE(focus)+meanCE(background). anchored adds1.0KL(frozen parent pitch distribution||student) on background ONLY,T1.0. source_replay computes same teacher queries butKLweight0. Same actual notes,labels,draws,parameter count,256updates,AdamW0.001clip1. No repeat cap, label change, teacher targets on divergent generated histories, fallback or alternate decoding.',hypothesis='Bounded source-fit/retention test. Strict isolated timing differs fromv261 shared-embedding/two-GRU models, but independent branches/replay/distillation are not novel universal cures; earlier failures retained. Structural rhythm function preservation is only for IDENTICALactual history, not guarantee of good rhythm after new generated pitches. Main comparison isolates backgroundKL given common isolation/replay; no new matched shared-encoder control, so cannot attribute all changes to isolation.',acceptance='Both anchored seeds pass existing generic gates vs source_replay and parent, zero direction12/constant8, source181exitexact>=95/101 and wrongly_same<=4/101, continued>=78/80, botholdpitch/source and dev retention. Source overfit/frozen rhythm alone never musicality approval. Fixedfinal256, no seed/checkpoint choice, KLdose fixed1,no tuning. Reused119dev and12prefixes notblind. No installer or production promotion.',rights_scope='Same personal-research admitted TRAINsources asv276, all license/group/dedup limitations retained. No new heldout model/source or commercial clearance.',installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 for line in alllines+[dev]:prepare_line(line,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];runs=[]
 def focus_score(m):
  m.eval()
  with torch.inference_mode():
   z=query_histories(m.pitch,prepared)[0];ys=z.argmax(-1);return dict(ce=float(F.cross_entropy(z,truth)),accuracy=float((ys==truth).float().mean()),exit_exact=sum(c['kind']=='exit' and int(y)==int(t) for c,y,t in zip(focus,ys,truth)),exit_wrongly_same=sum(c['kind']=='exit' and int(y)==127 for c,y in zip(focus,ys)),continued_exact=sum(c['kind']=='continue' and int(y)==127 for c,y in zip(focus,ys)))
 for seed in p['seeds']:
  saved=torch.load(parents[str(seed)],weights_only=False)['model']
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);parent=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);parent.load_state_dict(saved);parent.eval();m=IsolatedPitchModel(parent).eval()
   with torch.no_grad():assert all(torch.equal(a,b) for a,b in zip(query_histories(parent,prepared),isolated_queries(m,prepared)))
   initial=dict(source=source_scores(m,oldtask),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v),focus=focus_score(m));opt=torch.optim.AdamW(m.pitch.parameters(),lr=.001);g=torch.Generator().manual_seed(278000+seed);lg=torch.Generator().manual_seed(278500+seed);cache={};curve=[];start=0;path=folder/f'{arm}-{seed}-256.pt'
   if path.exists():
    ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);lg.set_state(ck['length_generator']);torch.set_rng_state(ck['torch_rng']);curve=ck['curve'];start=ck['updates']
   # Draw trace is persisted per checkpoint to reproduce partial resumes exactly.
   draws=[] if start==0 else ck['draws']
   for step in range(start,256):
    ids=torch.randint(len(bg),(32,),generator=g).tolist();lengths=[(16,32)[j] for j in torch.randint(2,(32,),generator=lg).tolist()];batch=[];ys=[]
    for index,length in zip(ids,lengths):
     li,i=bg[index];key=(li,i,length)
     if key not in cache:
      l=alllines[li];ns,_=runtime_window_notes(l['notes'],i,length,l['meter']);cache[key]=prepare_history(midi_note_history(ns,l['meter']))
     batch.append(cache[key]);ys.append(alllines[li]['targets'][i]['pitch_interval']+127)
    draws.append(dict(ids=ids,lengths=lengths));m.train();opt.zero_grad();z=query_histories(m.pitch,prepared+batch)[0];special=F.cross_entropy(z[:181],truth);normal=F.cross_entropy(z[181:],torch.tensor(ys))
    with torch.no_grad():teacher=query_histories(m.rhythm,batch)[0].softmax(-1)
    anchor=F.kl_div(z[181:].log_softmax(-1),teacher,reduction='batchmean');loss=special+normal+(anchor if arm=='anchored_replay' else 0);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.pitch.parameters(),1.);opt.step()
    if (step+1)%64==0:
     curve.append(dict(update=step+1,loss=float(loss.detach()),focus_ce=float(special.detach()),background_ce=float(normal.detach()),background_kl=float(anchor.detach()),gradient_norm=float(norm)));tmp=path.with_suffix('.tmp');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),length_generator=lg.get_state(),torch_rng=torch.get_rng_state(),draws=draws,curve=curve,updates=step+1,protocol_sha256=sha(pp)),tmp);tmp.replace(path);print(seed,arm,curve[-1],flush=True)
   assert all(torch.equal(value,saved[name]) for name,value in m.rhythm.state_dict().items());m.eval();final=dict(source=source_scores(m,oldtask),new_source=source_scores(m,extra),development=dev_scores(m,dev),sketches=sketch_rollouts(m,cases,v),focus=focus_score(m));run=dict(seed=seed,arm=arm,new_updates=256,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(path),frozen_rhythm_parameters_unchanged=True);write(result,run);runs.append(run);print('FINISHED',seed,arm,final['focus'],final['source'],flush=True)
 checks=[]
 for seed in p['seeds']:
  a=next(x for x in runs if x['seed']==seed and x['arm']=='source_replay');b=next(x for x in runs if x['seed']==seed and x['arm']=='anchored_replay');f=b['final']['focus'];checks.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches']),focus_fidelity=f['exit_exact']>=95 and f['exit_wrongly_same']<=4 and f['continued_exact']>=78))
 archive=folder/'recoverable-v278.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(pp,arcname=pp.name)
  for seed,path in parents.items():t.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-256.pt";t.add(path,arcname=path.name)
 passed=all(c['matched']['pilot_effective'] and c['parent']['pilot_effective'] and c['no_direction_or_constant'] and c['focus_fidelity'] for c in checks);write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,per_seed=checks,actual_new_optimizer_updates=1024,archive_sha256=sha(archive),pilot_screen_passed=passed,installed=False,promoted=False,music_quality_verified=False));print('COMPLETE',passed,flush=True)
if __name__=='__main__':main()
