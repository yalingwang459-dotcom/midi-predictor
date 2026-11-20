"""Current-input TRAIN-only shared-gradient audit. No optimizer or state mutation."""
import json,sys,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates,prepare_line,labels_for,LENGTHS
from training.relative_midi_model import RelativeMidiModel
from training.repertoire_midi_trial import expand_parent_heads
from training.source_pattern_exits import exit_kind
from training.midi_observation import runtime_window_notes,midi_note_history
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss

def fingerprint(m):
 h=hashlib.sha256()
 for k,t in sorted(m.state_dict().items()):h.update(k.encode());h.update(t.detach().numpy().tobytes())
 return h.hexdigest()
def cosine(a,b):return float(torch.dot(a.double(),b.double())/(a.double().norm()*b.double().norm()).clamp_min(1e-30))
def main():
 torch.set_num_threads(1);train,dev,_=load_candidates(ROOT);v=json.loads((ROOT/'training/reports/studio-source-exits-v218-protocol.json').read_text())['vocab'];oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab']
 for line in train:prepare_line(line,v)
 groups={};pools={}
 for li,line in enumerate(train):
  groups.setdefault(line['work'],[]).append(li);pools[li]=[i for i in range(len(line['targets'])) if exit_kind([n['pitch'] for n in line['notes']],i)]
 specs=[]
 for seed in (17,29):
  for stage,path in [('parent',f'training/research-archives/studio-relative-v203/relative-{seed}-1024.pt'),('control512',f'training/research-archives/studio-repertoire-v206/old_only-{seed}-512.pt')]:specs.append(dict(seed=seed,stage=stage,path=path,sha256=sha(ROOT/path)))
 pp=ROOT/'training/reports/studio-gradient-conflict-v222-protocol.json';protocol=dict(date='2026-11-20',models=specs,batches_per_model=16,queries_per_batch=60,variants=['uniform','low_replay','high_replay'],vocab=v,design='TRAIN-only read-only shared-parameter gradients under current causal MIDI inputs. Fixed16work-balanced batches, source and length RNG222000+seed; separate replay RNG223000+seed. Matched original draws, low replaces firstslot/high first3slots only at length>=4using true source exits. Measure pitch CE gradient versus remaining exact weighted role/duration/wait/onset loss gradient on shared non-head parameters. No gradient surgery, optimizer, label alteration, output repair or promotion. Parent is common v203relative checkpoint expanded to existing vocab; control512v206. Revisit historical gradient-conflict family with current input and replay design, not a new proven cause.',limits='Negative cosine is local parameter interference, not proof of cause, generalization or musicality. Sixteen correlated TRAIN batches, not population statistics. No dev/Sitt/Arban model queries.',optimizer_updates=0)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 rows=[];cache={}
 for spec in specs:
  m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);state=torch.load(ROOT/spec['path'],weights_only=False)['model'];m.load_state_dict(expand_parent_heads(state,oldv,v) if spec['stage']=='parent' else state);m.eval();before=fingerprint(m);params=[p for n,p in m.named_parameters() if not n.startswith('heads.')];g=torch.Generator().manual_seed(222000+spec['seed']);dg=torch.Generator().manual_seed(223000+spec['seed'])
  for batchid in range(16):
   queries=[]
   for work in sorted(groups):
    choices=groups[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(train[li]['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];replayed={}
    for slot in range(3):
     if lengths[slot]>=4 and pools[li]:replayed[slot]=pools[li][int(torch.randint(len(pools[li]),(1,),generator=dg))]
    queries.extend((li,i,lengths[slot],replayed.get(slot),slot) for slot,i in enumerate(ids))
   for arm in protocol['variants']:
    prepared=[];labels=[];replacements=0
    for li,index,length,selected,slot in queries:
     if selected is not None and (arm=='high_replay' or arm=='low_replay' and slot==0):index=selected;replacements+=1
     key=(li,index,length)
     if key not in cache:
      notes,_=runtime_window_notes(train[li]['notes'],index,length,train[li]['meter']);cache[key]=prepare_history(midi_note_history(notes,train[li]['meter']))
     prepared.append(cache[key]);labels.append(labels_for(train[li],[index]))
    b={k:torch.cat([q[k] for q in labels]) for k in labels[0]};z=query_histories(m,prepared);pitch=F.cross_entropy(z[0],b['labels'][:,0]);other=onset_attack_loss(z,b)-pitch
    def grad(loss):
     parts=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True);return torch.cat([(torch.zeros_like(p) if q is None else q).flatten() for p,q in zip(params,parts)]).detach()
    a=grad(pitch);t=grad(other);total=grad(pitch+other);torch.testing.assert_close(a+t,total,atol=1e-6,rtol=1e-4);dot=float(torch.dot(a.double(),t.double()));norms=[float(q.norm()) for q in (a,t)];rows.append(dict(seed=spec['seed'],stage=spec['stage'],batch=batchid,arm=arm,replacements=replacements,pitch_loss=float(pitch.detach()),other_weighted_loss=float(other.detach()),cosine=cosine(a,t),dot=dot,pitch_gradient_norm=norms[0],other_gradient_norm=norms[1]))
  assert fingerprint(m)==before and all(p.grad is None for p in m.parameters())
 summary=[]
 for spec in specs:
  for arm in protocol['variants']:
   q=[x for x in rows if x['seed']==spec['seed'] and x['stage']==spec['stage'] and x['arm']==arm];summary.append(dict(seed=spec['seed'],stage=spec['stage'],arm=arm,batches=len(q),negative_dot_batches=sum(x['dot']<0 for x in q),mean_cosine=sum(x['cosine'] for x in q)/len(q),mean_pitch_gradient_norm=sum(x['pitch_gradient_norm'] for x in q)/len(q),mean_other_gradient_norm=sum(x['other_gradient_norm'] for x in q)/len(q)))
 out=dict(complete=True,protocol_sha256=sha(pp),rows=rows,summary=summary,gradient_sum_identity_verified=True,model_states_unchanged=True,optimizer_updates=0,development_model_queries=0,reserved_model_queries=0,music_quality_verified=False,promoted=False);(ROOT/'training/reports/studio-gradient-conflict-v222.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
