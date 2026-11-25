"""Independent first512-update continuation replay from both seed17parents.
Verification copies only; their optimizer steps are not new experimental endpoints.
"""
import json,gzip,sys,bisect
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.studio_task_learning import load_candidates,prepare_line,labels_for,LENGTHS,sha
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.midi_observation import midi_note_history,runtime_window_notes
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-budget-v280-protocol.json';p=json.loads(pp.read_text());v=p['vocab'];old,dev,_=load_candidates(ROOT);legacy=old+admit_solo(ROOT)+admit_horn(ROOT);vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));extra=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));expanded=vocal+extra
 for l in expanded:l['history']=midi_note_history(l['notes'],l['meter'])
 for l in legacy+expanded:prepare_line(l,v)
 work={}
 for li,l in enumerate(legacy):work.setdefault(l['work'],[]).append(li)
 names=sorted(work);ends={}
 for name in names:
  e=[]
  for li in work[name]:e.append((e[-1] if e else 0)+len(legacy[li]['targets']))
  ends[name]=e
 results=[]
 for arm in ('old_vocal','expanded'):
  spec=p['parents'][f'{arm}:17'];path=ROOT/spec['path'];assert sha(path)==spec['sha256'];ck=torch.load(path,weights_only=False);active=vocal if arm=='old_vocal' else expanded;flat=[(li,i) for li,l in enumerate(active) for i in range(len(l['targets']))];g=torch.Generator();g.set_state(ck['generator']);lg=torch.Generator();lg.set_state(ck['length_generator']);sg=torch.Generator();sg.set_state(ck['source_sampler']['generator']);order=ck['source_sampler']['order'].clone();cursor=ck['source_sampler']['cursor'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);opt=torch.optim.AdamW(m.parameters(),lr=.001);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['torch_rng']);cache={}
  for step in range(1024,1536):
   all_old=[]
   for _ in range(60):
    name=names[int(torch.randint(len(names),(1,),generator=g))];pos=int(torch.randint(ends[name][-1],(1,),generator=g));k=bisect.bisect_right(ends[name],pos);li=work[name][k];i=pos-(ends[name][k-1] if k else 0);length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=g))];all_old.append((0,li,i,length))
   draws=all_old[:48]
   for _ in range(12):
    if cursor==len(order):order=torch.randperm(len(flat),generator=sg);cursor=0
    li,i=flat[int(order[cursor])];cursor+=1;length=(16,32)[int(torch.randint(2,(1,),generator=lg))];draws.append((1,li,i,length))
   prepared=[];labs=[]
   for pool,li,i,length in draws:
    key=(pool,li,i,length);l=(legacy,active)[pool][li]
    if key not in cache:
     notes,_=runtime_window_notes(l['notes'],i,length,l['meter']);cache[key]=prepare_history(midi_note_history(notes,l['meter']))
    prepared.append(cache[key]);labs.append(labels_for(l,[i]))
   m.train();opt.zero_grad();z=query_histories(m,prepared);batch={k:torch.cat([b[k] for b in labs]) for k in labs[0]};loss=onset_attack_loss(z,batch);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  actual=torch.load(ROOT/f'training/research-archives/studio-budget-v280/{arm}-17-1536.pt',weights_only=False)
  assert all(torch.equal(t,actual['model'][name]) for name,t in m.state_dict().items()),'model continuation mismatch'
  state=opt.state_dict();assert state['param_groups']==actual['optimizer']['param_groups']
  for pid,values in state['state'].items():
   for name,t in values.items():assert torch.equal(t,actual['optimizer']['state'][pid][name]),'optimizer continuation mismatch'
  assert torch.equal(g.get_state(),actual['generator']) and torch.equal(lg.get_state(),actual['length_generator']);assert cursor==actual['source_sampler']['cursor'] and torch.equal(order,actual['source_sampler']['order']) and torch.equal(sg.get_state(),actual['source_sampler']['generator']);results.append(dict(seed=17,arm=arm,replayed_verification_updates=512,model_and_optimizer_bit_exact=True,sampling_states_bit_exact=True));print('VERIFIED',arm,flush=True)
 out=dict(complete=True,protocol_sha256=sha(pp),results=results,verification_only_optimizer_replays=1024,new_experimental_optimizer_updates=0,scope='Independent sampler reconstruction, exact replay from1024to1536for both seed17arms. Not a new candidate run or complete all-arm3072replay.',music_quality_verified=False)
 (ROOT/'training/reports/studio-budget-boundary-v280-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
