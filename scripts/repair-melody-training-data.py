#!/usr/bin/env python3
"""Rebuild TRAIN folk source events conservatively; leave legacy holdouts byte-identical."""
import collections,importlib.util,json,sys,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from music21 import converter,stream,meter
from training.train import load_data
from training.cross_style_data import digest,score_material,make_rows
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('audit-melody-data.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def main():
 source=Path('training/data/expanded-repertoire-personal-v16');out=Path('training/data/source-integrity-personal-v29')
 if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
 manifest,rows,parent_hash=load_data(source);works=[dict(w) for w in manifest['works']];cache={};replacement={};details=[]
 for w in works:
  if w['split']!='train' or w['domain']!='traditional_tune':continue
  path=Path(w['source'])
  if digest(path)!=w['source_sha256']:raise ValueError('Source hash mismatch')
  if str(path) not in cache:
   with warnings.catch_warnings():warnings.simplefilter('ignore');opus=converter.parse(path,format='abc',forceSource=True)
   cache[str(path)]={str(s.metadata.number):s for s in opus.scores}
  score=cache[str(path)][str(w['source_tune_number'])];irregular=[]
  for m in score.parts[0].getElementsByClass(stream.Measure):
   ts=m.timeSignature or m.getContextByClass(meter.TimeSignature)
   if ts and abs(float(m.duration.quarterLength)+float(m.paddingLeft)+float(m.paddingRight)-float(ts.barDuration.quarterLength))>1e-6:irregular.append(dict(number=m.number,start=float(m.offset),duration=float(m.duration.quarterLength)))
  try:
   notes,timing,bounds=score_material(score);rs,dropped=make_rows(notes,timing,bounds,w['song_id'])
  except ValueError as exc:
   if str(exc)!='No source meter':raise
   rs=[];dropped={'no_verified_metric_bar':1}
  for r in rs:r.update({k:w[k] for k in ('song_id','composition_id','style','domain')})
  replacement[w['song_id']]=rs;details.append(dict(song_id=w['song_id'],old_samples=w['samples'],new_samples=len(rs),unverified_metric_bars=irregular,dropped=dropped));w['samples']=len(rs);w['dropped']=dropped;w['preprocessing']='v29: merge only explicit ties; omit unverified metric bars and quantized overlapping windows'
 result=[];seen=set()
 for r in rows['train']:
  if r['song_id'] in replacement:
   if r['song_id'] not in seen:result.extend(replacement[r['song_id']]);seen.add(r['song_id'])
  else:result.append(r)
 out.mkdir(parents=True);(out/'train.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in result))
 for split in ('validation','test'):(out/(split+'.jsonl')).write_bytes((source/(split+'.jsonl')).read_bytes())
 updated={**manifest,'dataset':'source-integrity-personal-v29','parent_manifest_sha256':parent_hash,'works':works,'files':{s+'.jsonl':digest(out/(s+'.jsonl')) for s in rows},'sample_counts':{s:len(result) if s=='train' else len(rs) for s,rs in rows.items()},'style_counts':{**manifest['style_counts'],'train':dict(collections.Counter(r['style'] for r in result))},'source_integrity_repair':dict(training_only=True,details=details,holdouts='Byte-identical legacy validation/test; contain unresolved metric annotations and are not a newly cleaned benchmark',pop_meter_status='61/80 train works have1/4headers; metadata disagreement not silently rewritten',phrase_status='No invented phrase labels; metric/navigation/rest resets are not musical phrase annotations')}
 (out/'manifest.json').write_text(json.dumps(updated,ensure_ascii=False,indent=2)+'\n');_,loaded,new_hash=load_data(out);stats=audit.row_audit(loaded['train'])
 if any(v['counts']['quantized_overlap_rows'] for v in stats.values()):raise ValueError('Overlapping quantized rows remain')
 if any(k not in ('0','1','meter_change','unknown_meter') and v for k,v in stats['traditional_tune']['phase_delta_error_ticks'].items()):raise ValueError('Unexplained folk metric phase jumps remain')
 report=dict(parent_data_hash=parent_hash,new_data_hash=new_hash,details=details,sample_counts=updated['sample_counts'],train_audit=stats,validation_test_byte_identical=all(updated['files'][s+'.jsonl']==manifest['files'][s+'.jsonl'] for s in ('validation','test')),scope='Prepared TRAIN-only research dataset, not trained or installed; excluding ambiguous annotations is conservative quarantine, not a recovered musical phrase or corrected source meter.',retrained=False,installed_in_desktop=False,music_quality_verified=False)
 Path('training/reports/melody-training-repair-v29.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(sample_counts=updated['sample_counts'],folk_phase=stats['traditional_tune']['phase_delta_error_ticks'],hash=new_hash),indent=2))
if __name__=='__main__':main()
