#!/usr/bin/env python3
"""Uncapped repeat-transition mining from canonical POP TRAINworks only."""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.train import load_data
from training.cross_style_data import midi_material,make_rows,digest
from training.temporal_note_model import dataset
from training.interval_note_model import unpack


def run_length(row):
 notes,_=unpack(row);last=notes[-1][2];n=0
 for note in reversed(notes):
  if note[2]!=last:break
  n+=1
 return n


def key(row):return row['song_id'],round(row['source_target_start'],8)


def build():
 out=Path('training/data/repeat-decision-personal-v22')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 manifest,rows,hash_=load_data('training/data/expanded-repertoire-personal-v16');old_keys={key(r) for r in rows['train']}
 repeat=[r for r in rows['train'] if run_length(r)>=2];added=[];sources=[]
 for w in manifest['works']:
  if w['split']!='train' or w['style']!='pop_song':continue
  path=Path(w['source'])
  if digest(path)!=w['source_sha256']:raise ValueError('Source changed')
  notes,timing,bounds=midi_material(path);all_rows,dropped=make_rows(notes,timing,bounds,w['song_id'],maximum=None)
  for r in all_rows:
   if key(r) in old_keys or run_length(r)<2:continue
   r.update({k:w[k] for k in ('song_id','composition_id','style','domain')});added.append(r);old_keys.add(key(r))
  sources.append(dict(composition_id=w['composition_id'],source_sha256=w['source_sha256'],full_clean_targets=len(all_rows)))
 repeat+=added;dataset(repeat,64);summary={}
 for threshold in (2,4,8,16):
  sub=[r for r in repeat if run_length(r)>=threshold]
  summary[str(threshold)]=dict(contexts=len(sub),next_repeat=sum(r['target_pitch']==r['previous_pitch'] for r in sub),next_change=sum(r['target_pitch']!=r['previous_pitch'] for r in sub))
 out.mkdir(parents=True,exist_ok=True);path=out/'repeat.jsonl';path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in repeat))
 report=dict(parent_data_hash=hash_,replay_examples=len(repeat)-len(added),added_examples=len(added),total_examples=len(repeat),styles=dict(Counter(r['style'] for r in repeat)),coverage=summary,sources=sources,
             files={'repeat.jsonl':digest(path)},selection='Only existing TRAINcanonical POPworks,all clean targets without128work cap; observed run>=2,both next-repeat/change,source boundaries preserved; include original repeat examples from every style',
             limitations='Extra mining POPonly; no new works or fake long-run targets; conditional repeat pool is biased vs natural global distribution; no commercial clearance')
 (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');Path('training/reports/repeat-decision-data-v22.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('sources','files')},indent=2))

if __name__=='__main__':build()
