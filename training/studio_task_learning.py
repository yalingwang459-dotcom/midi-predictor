"""Training/evaluation helpers for actual MIDI observations; no output repair."""
import gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as Q
import torch
from torch.nn import functional as F
from .midi_observation import midi_note_history,runtime_window_notes
from .persistent_attack_memory import completed_features
from .visible_current_note import visible_vector
from .attack_onset_delta import decode_onset_candidate
LENGTHS=(1,2,3,4,8,16,32)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_candidates(root):
 path=root/'training/research-archives/studio-midi-v196/candidates.json.gz';report=json.loads((root/'training/reports/studio-midi-task-v196.json').read_text());assert sha(path)==report['candidate_sha256'];lines=json.loads(gzip.decompress(path.read_bytes()));train=[x for x in lines if x['split']=='train_candidate'];dev=[x for x in lines if x['split']=='development'];protected=set(report['protected_groups'])
 assert len(train)==8 and len(dev)==1 and sum(len(x['targets']) for x in train)==6049
 assert all(x['group'] not in protected for x in train) and not ({x['group'] for x in train}&{x['group'] for x in dev})
 for line in lines:
  assert midi_note_history(line['notes'],line['meter'])==line['history'];assert len(line['targets'])==len(line['notes'])-1
  for i,t in enumerate(line['targets']):assert t['role']=='note_attack' and t['source_current_index']==i and t['source_target_index']==i+1 and t['pitch']==line['notes'][i+1]['pitch'] and t['pitch_interval']==t['pitch']-line['notes'][i]['pitch']
 return train,dev[0],report

def make_vocab(parent,train):
 if not train or any(line.get('split')!='train_candidate' for line in train):raise ValueError('Timing vocabulary requires TRAIN-only lines')
 out={k:list(parent[k]) for k in ('durations','waits','deltas')}
 for key,field in [('durations','duration_quarters'),('waits','silence_quarters'),('deltas','onset_delta_quarters')]:
  seen={Q(t[field]) for line in train for t in line['targets']};out[key]+=[str(x) for x in sorted(seen-set(map(Q,out[key])))]
 return out

def prepare_line(line,vocab):
 n=len(line['targets']);history=line['history'][:n];line['seq']=completed_features(history);line['metadata']=torch.tensor([visible_vector(e) for e in history]);labels=torch.zeros(n,4,dtype=torch.long);mask=torch.ones(n,4,dtype=torch.bool);onset=torch.zeros(n,dtype=torch.long);onset_mask=torch.ones(n,dtype=torch.bool)
 for i,t in enumerate(line['targets']):
  labels[i,0]=t['pitch_interval']+127;labels[i,1]=0
  for k,key,field in [(2,'durations','duration_quarters'),(3,'waits','silence_quarters'),(4,'deltas','onset_delta_quarters')]:
   values=list(map(Q,vocab[key]));v=Q(t[field])
   if v in values:
    if k==4:onset[i]=values.index(v)
    else:labels[i,k]=values.index(v)
   elif k==4:onset_mask[i]=False
   else:mask[i,k]=False
 line['batch']=dict(labels=labels,label_mask=mask,onset_labels=onset,onset_mask=onset_mask);return line

def labels_for(line,ids):return {k:v[ids] for k,v in line['batch'].items()}
def short_query(model,line,ids,lengths):
 if len(ids)!=len(lengths) or not ids:raise ValueError('Invalid short query batch')
 rows=[]
 for i,length in zip(ids,lengths):
  notes,_=runtime_window_notes(line['notes'],i,length,line['meter']);history=midi_note_history(notes,line['meter']);_,z=model.cache_init(history);rows.append(z)
 return [torch.cat([row[k] for row in rows],0) for k in range(5)]

def source_scores(model,lines):
 correct=total=repeat_correct=repeat_n=change_correct=change_n=0;model.eval()
 with torch.no_grad():
  for line in lines:
   ids=list(range(len(line['targets'])));z=model.queries(line['seq'],ids,line['metadata'])[0];truth=line['batch']['labels'][:,0];pred=z.argmax(-1);same=truth==127;ok=pred==truth;correct+=int(ok.sum());total+=len(ids);repeat_correct+=int(ok[same].sum());repeat_n+=int(same.sum());change_correct+=int(ok[~same].sum());change_n+=int((~same).sum())
 return dict(pitch_accuracy=correct/total,positions=total,repeat_accuracy=repeat_correct/max(repeat_n,1),repeat_positions=repeat_n,change_accuracy=change_correct/max(change_n,1),change_positions=change_n)

def dev_scores(model,line):
 model.eval();all_scores=[]
 with torch.no_grad():
  for length in LENGTHS:
   ids=list(range(len(line['targets'])));z=short_query(model,line,ids,[length]*len(ids));b=line['batch'];heads=[]
   for k in (0,2,3,4):
    target=b['onset_labels'] if k==4 else b['labels'][:,k];mask=b['onset_mask'] if k==4 else b['label_mask'][:,k];covered=int(mask.sum())
    heads.append(dict(head=k,covered=covered,total=len(ids),accuracy=float((z[k][mask].argmax(-1)==target[mask]).float().mean()) if covered else None,cross_entropy=float(F.cross_entropy(z[k][mask],target[mask])) if covered else None))
   all_scores.append(dict(requested_length=length,heads=heads))
 return all_scores

def flags(p):
 delta=[b-a for a,b in zip(p,p[1:])]
 return dict(same4=any(len(set(p[i:i+4]))==1 for i in range(len(p)-3)),same8=any(len(set(p[i:i+8]))==1 for i in range(len(p)-7)),alternating8=any(len(set(p[i:i+8]))==2 and all(p[j]==p[j-2] for j in range(i+2,i+8)) for i in range(len(p)-7)),constant_interval8=any(delta[i]!=0 and len(set(delta[i:i+8]))==1 for i in range(len(delta)-7)),same_direction12=any(all(x>0 for x in delta[i:i+12]) or all(x<0 for x in delta[i:i+12]) for i in range(len(delta)-11)))

def sketch_rollouts(model,cases,vocab):
 model.eval();results=[]
 with torch.no_grad():
  for case in cases:
   notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(case['pitches'])];generated=[];events=[];stop='completed'
   for _ in range(24):
    history=midi_note_history(notes,[4,4]);_,z=model.cache_init(history);e=history[-1];classes=[int(h[0].argmax()) for h in z]
    try:pred=decode_onset_candidate(classes,dict(pitch=e['pitch'],is_grace=False,pending_tie=True,onset_quarters=e['onset_quarters']),vocab['durations'],vocab['waits'],vocab['deltas'])
    except ValueError as error:stop=str(error);break
    if pred['onset_quarters'] is None:stop='unsupported_grace_timing';break
    start=float(Q(pred['onset_quarters']));duration=float(Q(pred['notated_duration_quarters']))
    if start<=notes[-1]['start_beat'] or start+duration>256:stop='outside Studio project range';break
    n=dict(pitch=pred['pitch'],start_beat=start,duration_beats=duration,velocity=notes[-1]['velocity']);notes.append(n);generated.append(n['pitch']);events.append(n)
   results.append(dict(case=case['name'],prefix=case['pitches'],pitches=generated,events=events,stop=stop,complete24=len(generated)==24,**flags(generated)))
 return results
