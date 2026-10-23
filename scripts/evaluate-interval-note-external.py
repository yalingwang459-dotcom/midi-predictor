"""New-work check after fixed training; never feeds external targets into model inputs."""
import argparse,collections,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.interval_note_model import IntervalNoteModel,dataset,features
from training.single_note_training import samples
from training.midi_data import read_midi,fingerprint
from training.openscore import COMMIT,digest
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--training-manifest',type=Path,required=True)
p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(4)
manifest=json.loads(a.training_manifest.read_text());converted=json.loads((a.source/'converted.json').read_text())
if converted['commit']!=COMMIT or converted['license']!='CC0-1.0':raise ValueError('Wrong corpus version/license')
checkpoint=torch.load(a.checkpoint,weights_only=True,map_location='cpu');model=IntervalNoteModel();model.load_state_dict(checkpoint['model'],strict=True);model.eval()
old=set(manifest['works']);old_hashes=set();new=[]
for row in converted['scores']:
 midi=a.source/row['midi']
 if digest(midi.read_bytes())!=row['midi_sha256']:raise ValueError('MIDI changed')
 song=read_midi(midi);fp=fingerprint(song['tracks'])
 if row['work_id'] in old:old_hashes.add(fp)
 else:new.append((row,song,fp))
results=[]
with torch.inference_mode():
 for row,song,fp in new:
  if fp in old_hashes:raise ValueError('Exact old/new music duplicate')
  rows=[sample for t in song['tracks'] if not t['is_drum'] for sample in samples(t['notes'],row['work_id'],t['program'],boundaries=set(row.get('conversion',{}).get('window_boundaries_beats',[]))|{time for time,_ in song['meters'][1:]}|{time for time,_ in song['tempos'][1:]})]
  if not rows:continue
  x,y,last,prior,_=dataset(rows);pred=[];top3=[]
  for begin in range(0,len(x),256):
   z=model(x[begin:begin+256])[0];pred.extend((z.argmax(-1)-127).tolist());top3.extend((z.topk(3).indices-127).tolist())
  predicted=torch.tensor(pred);truth=y[:,0]-127;motion=last-prior;naive=(last+motion).clamp(0,127)-last
  masks=dict(all=torch.ones(len(x),dtype=torch.bool),repeated=truth==0,nonrepeated=truth!=0,turns=(truth*motion)<0,continues=(truth*motion)>0,leaps=truth.abs()>=5)
  metrics={}
  for name,mask in masks.items():
   if not mask.any():continue
   metrics[name]=dict(examples=int(mask.sum()),pitch_hits=int((predicted[mask]==truth[mask]).sum()),
         repeat_hits=int((truth[mask]==0).sum()),continue_hits=int((naive[mask]==truth[mask]).sum()),
         direction_hits=int((predicted[mask].sign()==truth[mask].sign()).sum()))
  results.append(dict(work_id=row['work_id'],score_id=row['id'],sha256=row['midi_sha256'],metrics=metrics,
      top3_hits=int((torch.tensor(top3)==truth[:,None]).any(-1).sum()),predicted_repeats=int((predicted==0).sum())))
summary={}
for group in ['all','repeated','nonrepeated','turns','continues','leaps']:
 sums=collections.Counter()
 for r in results:sums.update(r['metrics'].get(group,{}))
 if sums['examples']:
  n=sums['examples'];summary[group]=dict(examples=n,pitch_accuracy=sums['pitch_hits']/n,repeat_last_accuracy=sums['repeat_hits']/n,
        continue_interval_accuracy=sums['continue_hits']/n,direction_accuracy=sums['direction_hits']/n)
prompts=[]
for name,pitches in [('two_same',[79,79]),('descending',[79,77,75,73,71,69,68,66,64,63]),('motif',[60,64,67,64,60,64,67]),('turn',[60,62,64,65,64,62])]:
 notes=[(i*12,0,pitch,12,80) for i,pitch in enumerate(pitches)]
 with torch.inference_mode():
  logits=model(torch.tensor([features(notes)]))[0][0];probs=logits.softmax(-1);top=probs.topk(5)
 candidates=[dict(pitch=pitches[-1]+i-127,probability=prob) for i,prob in zip(top.indices.tolist(),top.values.tolist())]
 prompts.append(dict(name=name,context=pitches,candidates=candidates))
report=dict(training_steps=checkpoint['step'],training_work_count=manifest['song_counts']['train'],new_work_count=len(results),
            summary=summary,works=results,prompts=prompts,
            aggregate_top3_accuracy=sum(r['top3_hits'] for r in results)/sum(r['metrics']['all']['examples'] for r in results),
            no_repetition_or_direction_rule=True,installed_in_desktop=False,music_quality_verified=False,
            limitations=['Exact original notes and motion direction are objective proxies, not aesthetic ratings','Additional works from same classical collection, no pop/R&B or modern-production validation','Only original 9 works used for weight training; best epoch chosen from original validation work','Illustrative prompts inspected only after checkpoint selection, not used as training data'])
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='works'},indent=2))
