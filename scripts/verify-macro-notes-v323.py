"""Independent exhaustive source/feature whitelist/vocabulary verification."""
import collections,gzip,hashlib,json
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 info=json.loads((ROOT/'training/reports/macro-notes-v323-preparation.json').read_text());pp=ROOT/'training/reports/macro-notes-v323-protocol.json';p=json.loads(pp.read_text());assert sha(ROOT/'scripts/prepare-macro-notes-v323.py')==p['implementation_sha256'] and sha(pp)==info['protocol_sha256'];data=ROOT/'training/research-archives/macro-notes-v323/rows.json.gz';vfile=data.parent/'train-vocabulary.json';assert sha(data)==info['dataset_sha256'] and sha(vfile)==info['vocabulary_sha256'];rows=json.loads(gzip.decompress(data.read_bytes()));original={}
 for domain,relative in [('old','notochord-v286/prospective-adaptation-rows.json.gz'),('new','instrument-adaptation-v297/source-rows.json.gz')]:
  source=ROOT/'training/research-archives'/relative;assert sha(source)==p['sources'][domain];original[domain]=json.loads(gzip.decompress(source.read_bytes()))
 fields={'pitch','velocity','wait_seconds','duration_seconds','wait_quarters','duration_quarters','interval_from_previous'};seen=collections.defaultdict(set);dv=set();wv=set();groups={'train':set(),'development':set()};oov={};checks=0;labels=0
 for rec in rows:
  meta=rec['metadata'];source=original[meta['domain']][meta['source_row']];split='train' if source.get('domain',source.get('split')) in ('train','train_Torinesi') else 'development';assert split==meta['split'] and meta['work_group']==source['group'];groups[split].add(source['group']);assert set(rec['input'])=={'notes'};end=source['target_event_index'];events=[dict(e) for e in source['events'][max(0,end-2*meta['requested_length']):end]];events[0]['time']=0.;assert len(rec['input']['notes'])*2==len(events);previous=None
  for i,note in enumerate(rec['input']['notes']):
   assert set(note)==fields;on,off=events[2*i:2*i+2];assert note['pitch']==on['pitch']==off['pitch'] and note['velocity']==on['vel'] and off['vel']==0 and note['wait_seconds']==on['time'] and note['duration_seconds']==off['time'];assert note['interval_from_previous']==(None if previous is None else note['pitch']-previous);previous=note['pitch'];assert Fraction(note['duration_quarters'])>0 and Fraction(note['wait_quarters'])>=0;checks+=1
  target=rec['target'];assert set(target)==fields;on,off=source['events'][end:end+2];assert target['pitch']==on['pitch']==off['pitch'] and target['velocity']==on['vel'] and off['vel']==0 and target['wait_seconds']==on['time'] and target['duration_seconds']==off['time'] and target['interval_from_previous']==target['pitch']-previous;assert Fraction(target['duration_quarters'])>0 and Fraction(target['wait_quarters'])>=0;labels+=1;seen[meta['domain'],meta['source_row']].add(meta['requested_length'])
  if split=='train':dv.add(target['duration_quarters']);wv.add(target['wait_quarters'])
  for note in rec['input']['notes']+[target]:
   for stem in ('duration','wait'):assert abs(float(Fraction(note[stem+'_quarters']))-note[stem+'_seconds']*4/3)<1e-8
 assert labels==66492 and len(seen)==11082 and all(lengths=={1,2,3,4,8,16} for lengths in seen.values()) and not groups['train']&groups['development'];vocab=json.loads(vfile.read_text());assert vocab['duration_quarters']==sorted(dv,key=Fraction) and vocab['wait_quarters']==sorted(wv,key=Fraction)
 out=dict(complete=True,optimizer_updates=0,new_models=0,all_views_verified=labels,all_observed_notes_verified=checks,all_target_fields_and_intervals_source_exact=True,input_fields_whitelisted_no_labels_or_group_metadata=True,all_duration_quarters_positive=True,train_only_vocabulary_recomputed=True,all_source_splits_and_six_views_per_position_preserved=True,scope='Datarepresentationonly,nogeneratedmusicqualityclaim.')
 (ROOT/'training/reports/macro-notes-v323-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
